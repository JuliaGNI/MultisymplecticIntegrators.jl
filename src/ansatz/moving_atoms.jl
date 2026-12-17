"""
    MovingAtomAnsatz(kind; atoms = 1, nq)

A field of a few moving atoms for [`MethodOfLines`](@ref), whose parameters `θ` are the unknowns
of time, on a uniform rule in space. On the problem's `xspan = (a, b)`, `L = b − a`, the field is

- `kind = :gaussian`: `u(x; θ) = Σ_k a_k exp(−sin²(π(x − x_k)/L) / w_k²)`, `K = atoms` periodic
  Gaussian atoms of amplitude `a_k`, centre `x_k` and width `w_k`, with
  `θ = (a_1, …, a_K, x_1, …, x_K, w_1, …, w_K)`, `3K` parameters;
- `kind = :breather`: `u(x; θ) = 4 atan(A / cosh(η x))`, a sine-Gordon breather of amplitude `A`
  and inverse width `η`, with `θ = (A, η)`, 2 parameters.

The Gaussian field is `L`-periodic in `x` and in each centre `x_k`; the centres are not wrapped
into the span. The breather is centred at `x = 0` in absolute coordinates, whatever the span, and
is not periodic. The field has one component.

The rule has the `nq` nodes `x_j = a + L(j − 1)/nq` and the weights `L/nq`, `j = 1, …, nq`: the
rectangle rule, which is the trapezoidal rule of a periodic integrand. The anchor of a
[`MethodOfLines`](@ref) acts on the centres and the widths, `K+1:3K`, of the Gaussian atoms and on
both parameters of the breather.

`atoms` is read and checked by `:gaussian` alone; `:breather` ignores it. The constructor throws
an `ArgumentError` for a `kind` other than `:gaussian` and `:breather`, for `atoms` of
`:gaussian` that is not an integer of at least 1 or is a `Bool`, and for `nq` that is not an
integer of at least the number of parameters or is a `Bool`. The constructor
`MovingAtomAnsatz{kind}(atoms, nq)` makes the same checks.

# Scale

The start check of [`MethodOfLines`](@ref) and the overlap monitor do not change when the
amplitudes of Gaussian atoms are scaled, each by a nonzero factor, because the field is linear in
each amplitude and both equilibrate the columns of the tangent map. The breather's `A` enters the
field nonlinearly, and the singular values that both read change with it. The collapse of an
amplitude is read by [`atom_amplitude`](@ref).
"""
struct MovingAtomAnsatz{Kind}
    atoms::Int
    nq::Int
    function MovingAtomAnsatz{Kind}(atoms, nq) where {Kind}
        (Kind === :gaussian || Kind === :breather) ||
            throw(ArgumentError("kind must be :gaussian or :breather, got $(repr(Kind))"))
        if Kind === :gaussian
            (atoms isa Integer && !(atoms isa Bool) && atoms ≥ 1) ||
                throw(ArgumentError("atoms must be an integer of at least 1, " *
                                    "got $(repr(atoms))"))
        end
        K = Kind === :gaussian ? Int(atoms) : 1
        n = Kind === :gaussian ? 3K : 2
        (nq isa Integer && !(nq isa Bool) && nq ≥ n) ||
            throw(ArgumentError("nq must be an integer of at least the number of parameters " *
                                "$(n), got $(repr(nq))"))
        return new{Kind}(K, Int(nq))
    end
end

function MovingAtomAnsatz(kind; atoms = 1, nq)
    (kind === :gaussian || kind === :breather) ||
        throw(ArgumentError("kind must be :gaussian or :breather, got $(repr(kind))"))
    return MovingAtomAnsatz{kind}(atoms, nq)
end

"""
    atom_parameters(ansatz::MovingAtomAnsatz)

The number of parameters of the ansatz: `3K` for `K` Gaussian atoms and 2 for the breather.
"""
atom_parameters(ansatz::MovingAtomAnsatz{:gaussian}) = 3 * ansatz.atoms
atom_parameters(::MovingAtomAnsatz{:breather}) = 2

"""
    atom_nonlinear(ansatz::MovingAtomAnsatz)

The indices of the parameters that the field does not depend on linearly, on which the anchor of a
[`MethodOfLines`](@ref) acts: the centres and the widths `K+1:3K` of the Gaussian atoms, and both
parameters of the breather.
"""
atom_nonlinear(ansatz::MovingAtomAnsatz{:gaussian}) = (ansatz.atoms + 1):(3 * ansatz.atoms)
atom_nonlinear(::MovingAtomAnsatz{:breather}) = 1:2

# The indices of the parameters that the field depends on linearly: the amplitudes of the
# Gaussian atoms, and none of the breather's.
atom_linear(ansatz::MovingAtomAnsatz{:gaussian}) = 1:(ansatz.atoms)
atom_linear(::MovingAtomAnsatz{:breather}) = 1:0

"""
    nested_quadrature(ansatz::MovingAtomAnsatz, problem)

The nodes `x_j = a + L(j − 1)/nq` and the weights `L/nq`, `j = 1, …, nq`, of the ansatz's uniform
rule on the problem's `xspan = (a, b)`, `L = b − a`, in the element type `T` of the problem.
"""
function nested_quadrature(ansatz::MovingAtomAnsatz, problem::LagrangianPDEProblem{T}) where {T}
    a, b = xspan(problem)
    L = b - a
    nq = ansatz.nq
    nodes = [a + L * (j - 1) / nq for j in 1:nq]
    weights = fill(L / nq, nq)
    return nodes, weights
end

"""
    nested_field(ansatz::MovingAtomAnsatz, θ, x, span)

The field `u(x; θ)` of the ansatz at the point `x`, with the flat parameters `θ`, on
`span = (a, b)`, the problem's `xspan`, as a one-tuple: its one component.
"""
function nested_field(ansatz::MovingAtomAnsatz{:gaussian}, θ, x, span)
    a, b = span
    L = b - a
    K = ansatz.atoms
    u = zero(promote_type(eltype(θ), typeof(x)))
    for k in 1:K
        xk = θ[K + k]
        w = θ[2K + k]
        s = sin(oftype(x, π) * (x - xk) / L)
        u += θ[k] * exp(-s^2 / w^2)
    end
    return (u,)
end

function nested_field(::MovingAtomAnsatz{:breather}, θ, x, span)
    A, η = θ[1], θ[2]
    return (4 * atan(A / cosh(η * x)),)
end

"""
    check_atom_parameters(ansatz, θ, shown, precision)

Refuse parameters `θ` of the ansatz that are not finite, Gaussian widths that are not positive and
a breather's `η` that is not positive. `shown` is the vector that a message prints for a parameter
that is not finite, and `precision` the suffix of every message, such as `" in Float32"`.
"""
function check_atom_parameters(ansatz::MovingAtomAnsatz, θ, shown, precision)
    all(isfinite, θ) ||
        throw(ArgumentError("the parameters must be finite$(precision), got $(shown)"))
    check_atom_scales(ansatz, θ, precision)
    return nothing
end

function check_atom_scales(ansatz::MovingAtomAnsatz{:gaussian}, θ, precision)
    K = ansatz.atoms
    widths = θ[(2K + 1):(3K)]
    all(w -> w > 0, widths) ||
        throw(ArgumentError("the widths must be positive$(precision), got $(widths)"))
    return nothing
end

function check_atom_scales(::MovingAtomAnsatz{:breather}, θ, precision)
    η = θ[2]
    η > 0 || throw(ArgumentError("η must be positive$(precision), got $(η)"))
    return nothing
end

"""
    check_atom_components(ansatz, problem)

Refuse a problem of more than one component: a `DimensionMismatch`.
"""
function check_atom_components(::MovingAtomAnsatz, problem::LagrangianPDEProblem)
    D = components(problem)
    D == 1 ||
        throw(DimensionMismatch("the moving-atom ansatz has 1 component and the problem $(D)"))
    return nothing
end

"""
    atom_mass(ansatz, problem, θ)

The equilibrated mass `M̃ = J̃ᵀJ̃` of the ansatz at the parameters `θ`, in the element type `T` of
the problem, with `J̃ = diag(√w) ∂u/∂θ` at the nodes and weights `w` of the rule, by ForwardDiff,
and each nonzero column of `J̃` scaled to unit norm; a zero column, of a parameter the field does
not depend on at `θ`, stays zero. Its singular values, which
[`legendre_nondegeneracy`](@ref) reads, monitor the overlap of the atoms: their ratio does not
change when the amplitudes of Gaussian atoms are scaled, each by a nonzero factor, and falls to
zero where two atoms coincide. The scaling also hides an amplitude near zero: the columns that the
amplitude multiplies, of the centre and the width of a Gaussian atom or of the breather's `η`,
return to unit norm, so the ratio falls to zero only where the amplitude is zero;
[`atom_amplitude`](@ref) reads that collapse. It throws a `DimensionMismatch` for `θ` of another
length than the ansatz's number of parameters.
"""
function atom_mass(ansatz::MovingAtomAnsatz, problem::LagrangianPDEProblem{T},
        θ::AbstractVector) where {T}
    n = atom_parameters(ansatz)
    length(θ) == n ||
        throw(DimensionMismatch("θ has $(length(θ)) entries and the moving-atom ansatz $(n) " *
                                "parameters"))
    nodes, weights = nested_quadrature(ansatz, problem)
    span = xspan(problem)
    J = jacobian(ϑ -> [first(nested_field(ansatz, ϑ, x, span)) for x in nodes],
        convert(Vector{T}, θ))::Matrix{T}
    J .*= sqrt.(weights)
    for j in axes(J, 2)
        c = norm(view(J, :, j))
        iszero(c) || (J[:, j] ./= c)
    end
    return J' * J
end

# The indices of the amplitudes: those of the Gaussian atoms, and the breather's `A`.
amplitude_indices(ansatz::MovingAtomAnsatz{:gaussian}) = atom_linear(ansatz)
amplitude_indices(::MovingAtomAnsatz{:breather}) = 1:1

"""
    atom_amplitude(ansatz, θ)

The collapse indicator of the ansatz at the parameters `θ`: the smallest absolute amplitude,
`min_k |a_k|` of the Gaussian atoms and `|A|` of the breather. It falls to zero with an amplitude,
where the overlap monitor [`atom_mass`](@ref) stays away from zero until the amplitude is zero, and
it scales with the amplitudes, so the caller compares it with the amplitude scale of the problem.
It throws a `DimensionMismatch` for `θ` of another length than the ansatz's number of parameters.
"""
function atom_amplitude(ansatz::MovingAtomAnsatz, θ::AbstractVector)
    n = atom_parameters(ansatz)
    length(θ) == n ||
        throw(DimensionMismatch("θ has $(length(θ)) entries and the moving-atom ansatz $(n) " *
                                "parameters"))
    return minimum(abs, view(θ, amplitude_indices(ansatz)))
end

"""
    fit_parameters(ansatz::MovingAtomAnsatz, problem, start) -> Vector{T}

The parameters of the moving-atom ansatz that fit the problem's initial `u` at the nodes of the
ansatz's rule in the least-squares sense, weighted by the rule's weights, from the parameters
`start`, in the element type `T` of the problem.

The fit is GeometricSolvers' `GaussNewton` with a truncated SVD and the `LevenbergMarquardt`
globalisation, at the options of the fit of a [`NestedSymbolicAnsatz`](@ref): on the reduced
problem of a `VariableProjection` over the amplitudes `1:K` of the Gaussian atoms, and on both
parameters of the breather. It throws a `DimensionMismatch` for a problem of more than one
component and for a `start` of another length than the ansatz's number of parameters, and an
`ArgumentError` for an initial `u` that is not finite at a node, before any solve. It returns the
solver's last iterate whatever the status of the solve; the values of `start` are checked by
[`MethodOfLines`](@ref), and the residual of the fit is the caller's check.
"""
function fit_parameters(ansatz::MovingAtomAnsatz, problem::LagrangianPDEProblem{T},
        start::AbstractVector) where {T}
    check_atom_components(ansatz, problem)
    n = atom_parameters(ansatz)
    length(start) == n ||
        throw(DimensionMismatch("start has $(length(start)) entries and the moving-atom " *
                                "ansatz $(n) parameters"))
    nodes, weights = nested_quadrature(ansatz, problem)
    target = vec(problem.ics_function(nodes, problem.params).u)
    for i in eachindex(nodes)
        isfinite(target[i]) ||
            throw(ArgumentError("the initial u is not finite at the node x = $(nodes[i]), " *
                                "got $(target[i])"))
    end
    roots = sqrt.(weights)
    span = xspan(problem)
    function residual!(r, θ, _)
        for i in eachindex(nodes)
            r[i] = roots[i] * (first(nested_field(ansatz, θ, nodes[i], span)) - target[i])
        end
        return r
    end
    problem_ls = GeometricSolvers.LeastSquaresProblem(residual!, length(nodes))
    options = GeometricSolvers.Options(T; f_abstol = zero(T), f_reltol = zero(T),
        x_reltol = 4 * eps(T), max_iterations = 200)
    θ0 = Vector{T}(start)
    method = GeometricSolvers.GaussNewton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.LevenbergMarquardt(T))
    linear = atom_linear(ansatz)
    θ, _ = if isempty(linear)
        GeometricSolvers.solve(problem_ls, θ0, method; options)
    else
        GeometricSolvers.solve(
            GeometricSolvers.VariableProjection(problem_ls, collect(linear)),
            θ0, method; options)
    end
    return convert(Vector{T}, θ)
end
