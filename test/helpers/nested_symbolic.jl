# Shared helpers for `test/ansatz/nested_symbolic.jl` and
# `test/ansatz/nested_symbolic_derivatives.jl`.

function kink_chain()
    NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (exp,)),
        DictionaryLayer(1, (x -> 4atan(x),)))
end
periodic_chain() = NestedSymbolicChain(Linear(4, 2))
function airy_chain()
    nested_symbolic_pr(1, (exp, cos, sin); use_bias = false, channels = (1, 2, 2))
end
raw_chain() = nested_symbolic_pr(1, (exp, sin); use_bias = true, include_constant = true)

function kink_ansatz(; derivatives = :forwarddiff)
    NestedSymbolicAnsatz(kink_chain(); x_boundary = Free(), ncells = 64, nq = 6,
        quadrature_span = (-16, 16), derivatives)
end
function periodic_ansatz(; modes = (1, 3), chain = periodic_chain(), kwargs...)
    NestedSymbolicAnsatz(
        chain; x_boundary = Periodic(), modes, ncells = 16, nq = 4, kwargs...)
end
function airy_ansatz(; derivatives = :forwarddiff)
    NestedSymbolicAnsatz(airy_chain(); x_boundary = Dirichlet(), ncells = 16, nq = 4,
        derivatives)
end

"""
    relative_error(problem, result)

The relative discrete L² error of the last stored `u` against the problem's exact solution at the
nodes of `xgrid`, all components.
"""
function relative_error(problem, result)
    nodes = collect(xgrid(problem))
    exact = problem.solutions.u(result.solution.t[end], nodes, problem.params)
    return norm(result.solution.u[end] .- exact) / norm(exact)
end

"""
    momentum_history(problem, method)

The parameters and momenta `(θₙ, pₙ)` of every step of a run, the start included, read from the
cache after each step.
"""
function momentum_history(problem, method)
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    history = [(copy(c.θ0), copy(c.p0))]
    solve!(init(GeometricSolution(problem), int, 1, ntime(problem);
        callback = (run, n, status) -> push!(history, (copy(c.θ), copy(c.p)))))
    return history
end

# The generator of the rotation of the two components on the flat parameters of `Linear(4, 2)`,
# whose weight `W` is 2 × 4 and flattened column by column: each column `(W₁ⱼ, W₂ⱼ)` turns to
# `(−W₂ⱼ, W₁ⱼ)`.
function rotation_generator(θ)
    g = similar(θ)
    for j in 1:2:length(θ)
        g[j] = -θ[j + 1]
        g[j + 1] = θ[j]
    end
    return g
end

angular_momenta(history) = [dot(p, rotation_generator(θ)) for (θ, p) in history]

# A refusal with its exception type and a message matched from its start.
function refuses(f, ::Type{E}, pattern::Regex) where {E}
    err = try
        f()
        nothing
    catch e
        e
    end
    return err isa E && occursin(pattern, err.msg)
end
