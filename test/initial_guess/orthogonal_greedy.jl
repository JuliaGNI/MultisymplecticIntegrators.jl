using GeometricIntegratorsBase
import GeometricSolvers
using LinearAlgebra: dot, norm
using MultisymplecticIntegrators
using Test

import GeometricBase: timestep, timespan
import GeometricIntegratorsBase: GeometricIntegrator, cache

include("../helpers/testsetup.jl")
include("../helpers/reference_values.jl")

const M = MultisymplecticIntegrators

"""
The factor by which the greedy fit may exceed the old `OGA2D` fit's error on the same slab, with the
values this tree measures beside it: the fit reaches `9.17e-2` at `S = 8` on the target
`sin(2πx) cos(πt)` over `[0, 1] × [0, 0.05]`, in both precisions, where the old dictionary and pick
rule reach `8.72e-2` and so bound it at `9.60e-2`. The dictionary's directions are of unit length,
so a ridge spans at most one radian across `[0, 1]`, and eight of them hold a fundamental and not
the second mode that `sin(2πx)` is. The old grid's direction list spans `[-π, π]` with both ends,
so one direction is listed there twice and every atom also appears negated, `tanh` being odd.
"""
const GREEDY_L2_FACTOR = 11 // 10

"""The default dictionary of the fit: `51 × 51` atoms at `Nw = Nb = 50`."""
const GREEDY_ATOMS = 51 * 51

"""
    greedy_slab(::Type{T}; S, D)

The cache of a network slab of `S` hidden units and `D` components on `x ∈ [0, 1]`, whose own rule
the fit reads its nodes and weights from.
"""
function greedy_slab(::Type{T}; S = 8, D = 1, quadrature_order = 4) where {T}
    problem = Wave.problem(T = T, D = D, timespan = (zero(T), T(0.05)), timestep = T(0.05),
        xstep = T(0.05))
    ansatz = NetworkAnsatz(S = S, D = D, xspan = (zero(T), one(T)), ncells = (2, 5),
        degree = 3, quadrature_order = quadrature_order)
    method = SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions())
    return ansatz, cache(GeometricIntegrator(problem, method)), problem
end

"""
The sample of a target `f(t, x)` at the points of a network slab's own rule, weighted.

The nodes of that rule are the slab's normalised time and its physical space coordinate, while a
target is a function of the physical time, as `network_target_values!` reads it: the point of node
`q` is `slab start + timestep * t̂[q]`.
"""
function greedy_sample(::Type{T}, c, problem, f) where {T}
    tnodes, xnodes = M.quadrature_points(c.ansatz)
    h = T(timestep(problem))
    t0 = T(first(timespan(problem)))
    D = M.noutputs(c.ansatz.ansatz)
    sample = Array{T, 3}(undef, length(tnodes), length(xnodes), D)
    for q in eachindex(tnodes), r in eachindex(xnodes)

        value = T(f(t0 + h * T(tnodes[q]), T(xnodes[r])))
        for d in 1:D
            sample[q, r, d] = value
        end
    end
    weights = [T(c.ansatz.tabulation.time.weight[q]) *
               T(c.ansatz.tabulation.space.weight[r])
               for q in eachindex(tnodes), r in eachindex(xnodes)]
    return sample, weights
end

"""The field of a parameter vector at the nodes of the slab's own rule."""
function greedy_field(::Type{T}, c, w) where {T}
    tnodes, xnodes = M.quadrature_points(c.ansatz)
    values = Array{T, 2}(undef, length(tnodes), length(xnodes))
    for q in eachindex(tnodes), r in eachindex(xnodes)

        values[q, r] = c.ansatz.ansatz.field(T[T(tnodes[q]), T(xnodes[r])], w)[1]
    end
    return values
end

"""The relative `L²` error of a fitted parameter vector against a sampled target."""
function greedy_error(::Type{T}, c, w, sample, weights) where {T}
    values = greedy_field(T, c, w)
    error = zero(T)
    scale = zero(T)
    for r in axes(values, 2), q in axes(values, 1)

        error += weights[q, r] * (values[q, r] - sample[q, r, 1])^2
        scale += weights[q, r] * sample[q, r, 1]^2
    end
    return sqrt(error / scale)
end

"""
    greedy_nodes(::Type{T}, c, sample, weights)

The slab's own rule as the flat vectors an atom of the old dictionary reads: a `2 × N` matrix
whose first row is the normalised time and whose second is the space coordinate of each node, the
node weights, and the first component of the sampled target, in the order the fit lays them out.
"""
function greedy_nodes(::Type{T}, c, sample, weights) where {T}
    tnodes, xnodes = M.quadrature_points(c.ansatz)
    N = length(tnodes) * length(xnodes)
    nodes = Matrix{T}(undef, 2, N)
    node_weights = Vector{T}(undef, N)
    target = Vector{T}(undef, N)
    n = 0
    for q in eachindex(tnodes), r in eachindex(xnodes)

        n += 1
        nodes[1, n] = T(tnodes[q])
        nodes[2, n] = T(xnodes[r])
        node_weights[n] = T(weights[q, r])
        target[n] = T(sample[q, r, 1])
    end
    return nodes, node_weights, target
end

"""
    old_oga2d_error(::Type{T}, nodes, weights, target; Nw = 50, Nb = 50, S = 8)

The relative `L²` error of the `OGA2D` dictionary and pick rule on the sample `target`: the bound
the greedy fit is held to, measured here instead of read from a reference.

Its dictionary is `Nw + 1` directions of `[-π, π]` with both ends, so the last entry repeats the
first, crossed with `Nb + 1` biases over the same interval; its atoms are
`tanh(w₁ t̂ + w₂ x + b)` at the nodes. It selects `S` atoms by the modulus of their projection on
the weighted residual, refitting the output weights by weighted least squares after each selection,
and it shares no code with the fit it measures.

`nodes` is a `2 × N` matrix of the slab's own nodes, and `weights` and `target` are vectors of
length `N`.
"""
function old_oga2d_error(::Type{T}, nodes::AbstractMatrix{T}, weights::AbstractVector{T},
        target::AbstractVector{T}; Nw = 50, Nb = 50, S = 8) where {T}
    nd, nb = Nw + 1, Nb + 1
    N = size(nodes, 2)
    table = Matrix{T}(undef, nd * nb, N)
    k = 0
    for θ in range(-T(π), T(π); length = nd), b in range(-T(π), T(π); length = nb)

        k += 1
        c, s = T(cos(θ)), T(sin(θ))
        for n in 1:N
            table[k, n] = tanh(c * nodes[1, n] + s * nodes[2, n] + b)
        end
    end
    chosen = Matrix{T}(undef, N, S)
    root_weights = sqrt.(weights)
    residual = copy(target)
    correlations = zeros(T, size(table, 1))
    coefficients = zeros(T, S)
    for s in 1:S
        for a in axes(table, 1)
            projection = zero(T)
            for n in 1:N
                projection += table[a, n] * residual[n] * weights[n]
            end
            correlations[a] = abs(projection)
        end
        chosen[:, s] = table[argmax(correlations), :]
        scaled = chosen[:, 1:s] .* root_weights
        coefficients[1:s] = scaled \ (target .* root_weights)
        residual = target - chosen[:, 1:s] * coefficients[1:s]
    end
    fitted = chosen * coefficients
    error = zero(T)
    scale = zero(T)
    for n in 1:N
        error += weights[n] * (fitted[n] - target[n])^2
        scale += weights[n] * target[n]^2
    end
    return sqrt(error / scale)
end

"""
The greedy fit as its definition states it, recomputed here with no code of the fit: the
closed-form dictionary of `Nw + 1` directions of `[0, 2π)` crossed with `Nb + 1` biases over
`[-π, π]`, the pick of each step by the modulus of the projection on the weighted residual, and the
Gram–Schmidt step that makes the rest of the residual orthogonal to the atom taken. It returns the
`S` picks as `(w₁, w₂, b)` triples and the modulus of every atom's projection at each step.

`nodes` is a `2 × N` matrix of the slab's own nodes, and `weights` and `target` are vectors of
length `N`.
"""
function closed_greedy(::Type{T}, nodes::AbstractMatrix{T}, weights::AbstractVector{T},
        target::AbstractVector{T}; Nw = 50, Nb = 50, S = 8) where {T}
    nd, nb = Nw + 1, Nb + 1
    m, N = nd * nb, size(nodes, 2)
    root = sqrt.(weights)
    dictionary = Matrix{T}(undef, m, 3)
    table = Matrix{T}(undef, m, N)
    for k in 1:m
        θ = 2 * T(π) * T((k - 1) ÷ nb) / T(nd)
        b = -T(π) + 2 * T(π) * T((k - 1) % nb) / T(nb - 1)
        dictionary[k, :] .= (cos(θ), sin(θ), b)
        for n in 1:N
            table[k, n] = root[n] * tanh(cos(θ) * nodes[1, n] + sin(θ) * nodes[2, n] + b)
        end
    end
    chosen = zeros(T, N, S)
    residual = root .* target
    taken = falses(m)
    picks = NTuple{3, T}[]
    correlations = Vector{T}[]
    for s in 1:S
        corr = abs.(table * residual)
        push!(correlations, corr)
        k = argmax(ifelse.(taken, zero(T), corr))
        push!(picks, (dictionary[k, 1], dictionary[k, 2], dictionary[k, 3]))
        taken[k] = true
        column = table[k, :] .* one(T)
        norm2 = dot(table[k, :], table[k, :])
        for j in 1:(s - 1)
            column .-= dot(view(chosen, :, j), column) .* view(chosen, :, j)
        end
        gain = sqrt(dot(column, column))
        gain > sqrt(eps(T) * norm2) || break
        chosen[:, s] .= column ./ gain
        residual .-= dot(view(chosen, :, s), residual) .* view(chosen, :, s)
    end
    return picks, correlations
end

"""The allocations of one fit of a fresh workspace, which build its tables, through a function
barrier."""
function first_fit_allocations(w, ansatz, sample, c)
    return @allocated M.fit!(w, OrthogonalGreedy(), ansatz, sample, c)
end

"""The allocations of one fit of a workspace whose tables the first fit built, through a function
barrier."""
function fit_allocations(w, ansatz, sample, c)
    M.fit!(w, OrthogonalGreedy(), ansatz, sample, c)
    return @allocated M.fit!(w, OrthogonalGreedy(), ansatz, sample, c)
end

"""The allocations of one `fit_network!` call on a warmed workspace, through a function barrier."""
function fit_network_allocations(
        f, method, sample, tabulation, S, D, activation::Act) where {Act}
    M.fit_network!(f, method, sample, tabulation, S, D, activation)
    return @allocated M.fit_network!(f, method, sample, tabulation, S, D, activation)
end

"""
    correlation_error(correlations, f, d)

The largest difference between the correlations of component `d` and the direct product
`transpose(f.table) * f.residual`, in units of `eps(T) * C_d`, where `C_d = ‖r_d‖ max_a ‖t_a‖`
bounds every correlation of that component by Cauchy–Schwarz.
"""
function correlation_error(correlations, f::M.NetworkFit{T}, d) where {T}
    direct = transpose(f.table) * view(f.residual, :, d)
    C = norm(view(f.residual, :, d)) * maximum(norm, eachcol(f.table))
    return maximum(abs, view(correlations, :, d) - direct) / (eps(T) * C)
end

"""
The bound of [`correlation_error`](@ref) after `n` atoms. The direct product rounds at a few
`eps(T) * C_d`. Each rank-1 update since the last refresh adds the rounding of a sum, a product
with the coefficient and an `N`-term projection, about `3 eps(T)` times `corr_scale[d]`, which the
refresh rule keeps within 4 times the untaken peak and so within `4 C_d`: `(12 n + 4)`.
"""
correlation_bound(n) = 12 * n + 4

"""The correlations of a fit without its refreshes: the initial product of the weighted sample,
followed by the rank-1 updates of the `n` atoms taken."""
function unrefreshed_correlations(f::M.NetworkFit{T}, sample, n) where {T}
    qx = size(sample, 2)
    r = similar(f.residual)
    for d in axes(sample, 3), q in axes(sample, 1), x in 1:qx
        k = (q - 1) * qx + x
        r[k, d] = f.sqrt_weights[k] * sample[q, x, d]
    end
    c = transpose(f.table) * r
    for s in 1:n, d in axes(r, 2)

        column = view(f.chosen, :, s)
        coefficient = dot(column, view(r, :, d))
        r[:, d] .-= coefficient .* column
        c[:, d] .-= coefficient .* (transpose(f.table) * column)
    end
    return c
end

"""The correlations of the step before the last of `n` atoms: the direct product with the residual
before that atom's update. The last coefficient before the triangular solve is
`coefficients[n, d] * gram[n, n]`."""
function stale_correlations(f::M.NetworkFit, n)
    previous = f.residual .+
               view(f.chosen, :, n) .* (view(f.coefficients, n:n, :) .* f.gram[n, n])
    return transpose(f.table) * previous
end

@testset "Orthogonal greedy" begin
    @testset "G1 the fit reproduces the seed on the §A case" for T in (Float64, Float32)
        ansatz, c, problem = greedy_slab(T)
        sample, weights = greedy_sample(T, c, problem,
            (t, x) -> sin(2 * π * x) * cos(π * t))
        w = zeros(T, ansatz.np)
        M.fit!(w, OrthogonalGreedy(), ansatz, sample, c)
        error = greedy_error(T, c, w, sample, weights)
        nodes, node_weights, target = greedy_nodes(T, c, sample, weights)
        @test error ≤ GREEDY_L2_FACTOR * old_oga2d_error(T, nodes, node_weights, target)
        # no atom is selected twice
        @test allunique(M.fit_atoms(w, ansatz))
        # the selection recomputed from its definition, on the closed form of the same dictionary:
        # the eight atoms written are the copy's picks in order, and each step's pick carries the
        # copy's largest correlation against the atoms the earlier steps left
        picks, correlations = closed_greedy(T, nodes, node_weights, target)
        atoms = M.fit_atoms(w, ansatz)
        dictionary = M.greedy_atoms(OrthogonalGreedy(), T)
        position(atom) = argmin([maximum(abs.(collect(atom) .- dictionary[k, :]))
                                 for k in axes(dictionary, 1)])
        @test length(atoms) == length(picks)
        for s in eachindex(picks)
            @test maximum(abs.(collect(atoms[s]) .- picks[s])) ≤ 4 * eps(T)
            left = setdiff(axes(dictionary, 1), position.(atoms[1:(s - 1)]))
            @test abs(correlations[s][position(atoms[s])]) ≥
                  (1 - 64 * eps(T)) * maximum(abs, correlations[s][left])
        end
        assert_no_upcast(w, T)
    end

    # The workspace of a fit is keyed on the parameters of its method as well as on its sizes: a
    # second fit on the same block, with a dictionary of the same size and another bias interval,
    # reads its own dictionary — a workspace keyed on sizes alone returns the first one's biases.
    @testset "G5 a second fit on one block reads its own dictionary" for T in (Float64, Float32)
        ansatz, c, problem = greedy_slab(T)
        sample, _ = greedy_sample(T, c, problem, (t, x) -> sin(2 * π * x) * cos(π * t))
        narrow = OrthogonalGreedy(bias_interval = (-1, 1))
        w = zeros(T, ansatz.np)
        M.fit!(w, OrthogonalGreedy(), ansatz, sample, c)
        M.fit!(w, narrow, ansatz, sample, c)
        _, fresh, _ = greedy_slab(T)
        expected = zeros(T, ansatz.np)
        M.fit!(expected, narrow, ansatz, sample, fresh)
        S = ansatz.S
        @test all(b -> -1 ≤ b ≤ 1, w[(2S + 1):(3S)])
        @test w == expected
    end

    # The bias interval keeps the float type it is given, an integer interval becomes `Float64`
    # through `float`, and two ends of different float types promote. The workspace's key holds the
    # method at the block's element type, so it is concretely typed.
    @testset "G6 the bias interval keeps its float type" begin
        @test OrthogonalGreedy(bias_interval = (-1.0f0, 1.0f0)).bias_interval isa
              Tuple{Float32, Float32}
        @test OrthogonalGreedy().bias_interval isa Tuple{Float64, Float64}
        @test OrthogonalGreedy().bias_interval === (-Float64(π), Float64(π))
        @test OrthogonalGreedy(bias_interval = (-1, 1)).bias_interval === (-1.0, 1.0)
        @test OrthogonalGreedy(bias_interval = (-1.0f0, 1.0)).bias_interval === (-1.0, 1.0)
        @test OrthogonalGreedy(bias_interval = (big(-1.0), big(1.0))).bias_interval isa
              Tuple{BigFloat, BigFloat}
        # the promoted ends must increase strictly
        @test_throws r"^ArgumentError: bias_interval must increase" OrthogonalGreedy(
            bias_interval = (0.5f0, 0.5))
        @test_throws r"^ArgumentError: bias_interval must increase" OrthogonalGreedy(
            bias_interval = (1, 0.5f0))
        for T in (Float64, Float32)
            @test isconcretetype(fieldtype(OrthogonalGreedy{T}, :bias_interval))
            @test fieldtype(M.NetworkFit{T}, :method) ===
                  Union{Nothing, OrthogonalGreedy{T}}
            # one dictionary, whichever float type the method carries its interval in
            single = OrthogonalGreedy(bias_interval = (-1.0f0, 0.5f0))
            double = OrthogonalGreedy(bias_interval = (-1.0, 0.5))
            @test M.greedy_atoms(single, T) == M.greedy_atoms(double, T)
            ansatz, c, problem = greedy_slab(T)
            sample, _ = greedy_sample(T, c, problem, (t, x) -> sin(2 * π * x) * cos(π * t))
            w₃₂, w₆₄ = zeros(T, ansatz.np), zeros(T, ansatz.np)
            M.fit!(w₃₂, single, ansatz, sample, c)
            @test c.ansatz.fit.method isa OrthogonalGreedy{T}
            _, fresh, _ = greedy_slab(T)
            M.fit!(w₆₄, double, ansatz, sample, fresh)
            @test w₃₂ == w₆₄
        end
        # A `BigFloat` slab converts the `Float64` ends of the method to new `BigFloat` objects
        # at every fit, and a second fit with the same method keeps the table the first one built.
        # GeometricSolvers' dense SVD, the linear solve of a network's default `Newton`, takes only
        # LAPACK element types (K104), so the slab names a `Newton` on the LU factorisation.
        T = BigFloat
        problem = Wave.problem(T = T, timespan = (zero(T), T(0.05)), timestep = T(0.05),
            xstep = T(0.05))
        ansatz = NetworkAnsatz(
            S = 2, xspan = (zero(T), one(T)), ncells = (2, 5), degree = 3,
            quadrature_order = 4)
        c = cache(GeometricIntegrator(problem,
            SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions());
            solver = GeometricSolvers.Newton(;
                linsolve = GeometricSolvers.LUFactorization())))
        sample, _ = greedy_sample(T, c, problem, (t, x) -> sin(2 * π * x) * cos(π * t))
        w, method = zeros(T, ansatz.np), OrthogonalGreedy(Nw = 4, Nb = 4)
        M.fit!(w, method, ansatz, sample, c)
        table = c.ansatz.fit.table
        M.fit!(w, method, ansatz, sample, c)
        @test c.ansatz.fit.table === table
        # a method of other ends builds the table again
        M.fit!(w, OrthogonalGreedy(bias_interval = (-1.0, 1.0), Nw = 4, Nb = 4), ansatz,
            sample, c)
        @test c.ansatz.fit.table !== table
    end

    @testset "G2 the dictionary holds no duplicate atom" for T in (Float64, Float32)
        method = OrthogonalGreedy()
        atoms = M.greedy_atoms(method, T)
        @test size(atoms) == (GREEDY_ATOMS, 3)
        @test eltype(atoms) === T
        # the 51 directions are the half-open circle: no direction appears twice, and each one is
        # crossed with every bias
        keys = [(atoms[k, 1], atoms[k, 2]) for k in axes(atoms, 1)]
        directions = unique(keys)
        @test length(directions) == 51
        @test all(count(==(d), keys) == 51 for d in directions)
        # every direction lies on the unit circle and on the closed-form half-open grid, and no two
        # of them is closer than half the grid's chord — a duplicate of the two ends is separated by
        # rounding alone, about `2.4e-16` in `Float64` and `1.7e-7` in `Float32`
        @test all(abs(hypot(d[1], d[2]) - one(T)) ≤ 4 * eps(T) for d in directions)
        closed_form = [(cospi(2 * T(j - 1) / T(51)), sinpi(2 * T(j - 1) / T(51)))
                       for j in eachindex(directions)]
        @test all(
            pair -> abs(pair[1][1] - pair[2][1]) ≤ 4 * eps(T) &&
                    abs(pair[1][2] - pair[2][2]) ≤ 4 * eps(T),
            zip(directions, closed_form))
        separations = [hypot(d[1] - e[1], d[2] - e[2])
                       for (i, d) in enumerate(directions), (k, e) in enumerate(directions)
                       if i < k]
        @test minimum(separations) ≥ sin(T(π) / T(51))
        # and no two atoms coincide in their two weights and their bias together
        @test allunique([(atoms[k, 1], atoms[k, 2], atoms[k, 3]) for k in axes(atoms, 1)])
    end

    @testset "G3 one greedy fit per component, and the memory bound" for T in (Float64, Float32)
        ansatz, c, problem = greedy_slab(T; D = 2)
        sample, _ = greedy_sample(T, c, problem, (t, x) -> sin(2 * π * x) * cos(π * t))
        sample[:, :, 2] .= T(0)
        w = zeros(T, ansatz.np)
        M.fit!(w, OrthogonalGreedy(), ansatz, sample, c)
        weights1 = M.output_weights(w, ansatz, 1)
        weights2 = M.output_weights(w, ansatz, 2)
        @test weights1 != weights2
        @test norm(weights2) ≤ sqrt(eps(T)) * max(norm(weights1), one(T))
        # the workspace of the default dictionary, measured on a fit of a fresh slab: the first fit
        # builds the dictionary's tables, and no fit after it allocates anything
        _, c2, _ = greedy_slab(T; D = 2)
        w2 = zeros(T, ansatz.np)
        @test first_fit_allocations(w2, ansatz, sample, c2) < 100_000_000
        @test fit_allocations(w2, ansatz, sample, c2) == 0
    end

    # A dictionary of four atoms fills at most four of the ten units, and the units the selection
    # passes over stay at zero whatever the vector held before the fit: the fit clears it and writes
    # only the atoms it took.
    @testset "G4 a short dictionary leaves the units it did not fill at zero" for T in (Float64,
        Float32)
        ansatz, c, problem = greedy_slab(T; S = 10)
        sample, _ = greedy_sample(T, c, problem, (t, x) -> sin(2 * π * x) * cos(π * t))
        w = ones(T, ansatz.np)
        M.fit!(w, OrthogonalGreedy(Nw = 1, Nb = 1), ansatz, sample, c)
        atoms = M.fit_atoms(w, ansatz)
        @test count(a -> a != (zero(T), zero(T), zero(T)), atoms) ≤ 4
        @test all(a -> a == (zero(T), zero(T), zero(T)), atoms[5:end])
        @test all(iszero, M.output_weights(w, ansatz, 1)[5:end])
    end

    @testset "G7 rank-1 correlation updates agree with direct projection and handle rejected atoms" for T in (
        Float64, Float32)
        # D = 2 with two distinct nonzero components agrees with direct table' * residual
        ansatz, c, problem = greedy_slab(T; S = 6, D = 2)
        sample1, _ = greedy_sample(T, c, problem, (t, x) -> sin(2 * π * x) * cos(π * t))
        sample2, _ = greedy_sample(T, c, problem, (t, x) -> cos(π * x) * (1 + t))
        sample = similar(sample1)
        sample[:, :, 1] .= sample1[:, :, 1]
        sample[:, :, 2] .= sample2[:, :, 2]
        w = zeros(T, ansatz.np)
        M.fit!(w, OrthogonalGreedy(Nw = 10, Nb = 10), ansatz, sample, c)
        f = c.ansatz.fit
        qt, qx = M.nquadrature(c.ansatz.tabulation.time),
        M.nquadrature(c.ansatz.tabulation.space)
        N, m = qt * qx, 11 * 11
        @test size(f.table) == (N, m)
        # worst measured 0.45 of the bound's unit, Float64 and Float32; the correlations of the
        # step before the last update must fail at the same bound
        n_main = count(>(0), f.selected)
        for d in 1:2
            @test correlation_error(f.correlations, f, d) ≤ correlation_bound(n_main)
            @test !(correlation_error(stale_correlations(f, n_main), f, d) ≤
                    correlation_bound(n_main))
        end
        @test eltype(w) === T
        # rejected linearly-dependent atoms (identity activation spans only {t, x, 1}, rank 3)
        f_lin = M.NetworkFit(T)
        n_lin = M.fit_network!(f_lin, OrthogonalGreedy(Nw = 4, Nb = 4), sample,
            c.ansatz.tabulation, 6, 2, identity)
        @test n_lin == 3
        @test all(isfinite, view(f_lin.coefficients, 1:3, :))
        # measured 0 in the bound's unit
        for d in 1:2
            @test correlation_error(f_lin.correlations, f_lin, d) ≤ correlation_bound(n_lin)
            @test !(correlation_error(stale_correlations(f_lin, n_lin), f_lin, d) ≤
                    correlation_bound(n_lin))
        end
        # deep greedy fit (S = 20 on the Wave initial condition): the correlations decay by 5+
        # orders of magnitude and stay within the bound; component 2 is zero, so component 1
        # takes the rank-1 updates and refreshes of `D ≥ 2`. Worst measured 0.28 of the bound's
        # unit; without the refreshes 2.6e3 (Float32) and 2.4e4 (Float64), against a bound of
        # 232 (Float32, 19 atoms) and 244 (Float64, 20 atoms)
        ans20, c20, prob20 = greedy_slab(T; S = 20, D = 1)
        s20_1, _ = greedy_sample(T, c20, prob20, (t, x) -> sin(π * x))
        s20 = zeros(T, size(s20_1, 1), size(s20_1, 2), 2)
        s20[:, :, 1] .= s20_1[:, :, 1]
        f20 = M.NetworkFit(T)
        n20 = M.fit_network!(f20, OrthogonalGreedy(), s20, c20.ansatz.tabulation, 20, 2,
            M.activation_function(ans20))
        @test allunique(view(f20.selected, 1:n20))
        @test all(isfinite, view(f20.coefficients, 1:n20, :))
        @test correlation_error(f20.correlations, f20, 1) ≤ correlation_bound(n20)
        @test !(correlation_error(unrefreshed_correlations(f20, s20, n20), f20, 1) ≤
                correlation_bound(n20))
        # one component takes the direct product after every atom, so the only error is the
        # product's own rounding, a few eps(T) * C_1: bound 4. The correlations of the step
        # before the last update must fail at that bound
        f20_1 = M.NetworkFit(T)
        n20_1 = M.fit_network!(
            f20_1, OrthogonalGreedy(), s20_1, c20.ansatz.tabulation, 20, 1,
            M.activation_function(ans20))
        @test correlation_error(f20_1.correlations, f20_1, 1) ≤ correlation_bound(0)
        @test !(correlation_error(stale_correlations(f20_1, n20_1), f20_1, 1) ≤
                correlation_bound(0))
        # unbalanced D = 2 decay: component 1 stays near 0.8 * initial peak while component 2
        # drops by 10^5x on step 1; per-component refresh keeps component 2 within the bound
        tb_u = c.ansatz.tabulation
        qt_u, qx_u = M.nquadrature(tb_u.time), M.nquadrature(tb_u.space)
        f_unbal = M.NetworkFit(T)
        M.fit_network!(
            f_unbal, OrthogonalGreedy(), zeros(T, qt_u, qx_u, 2), tb_u, 2, 2, tanh)
        tbl_u, sw_u = f_unbal.table, f_unbal.sqrt_weights
        kmax_u = argmax([norm(view(tbl_u, :, k)) for k in axes(tbl_u, 2)])
        a1_u = tbl_u[:, kmax_u] ./ norm(view(tbl_u, :, kmax_u))
        a2_u = tbl_u[:, 1] .- dot(a1_u, view(tbl_u, :, 1)) .* a1_u
        a2_u ./= norm(a2_u)
        r2_u = T(100) .* a1_u .+ T(1e-5) .* a2_u
        c2_u = maximum(abs, transpose(tbl_u) * r2_u)
        r1_u = T[isodd(q + r) ? one(T) : -one(T) for q in 1:qt_u for r in 1:qx_u]
        r1_u .*= T(0.8) * c2_u / maximum(abs, transpose(tbl_u) * r1_u)
        s_unbal = Array{T, 3}(undef, qt_u, qx_u, 2)
        for q in 1:qt_u, r in 1:qx_u

            n_idx = (q - 1) * qx_u + r
            s_unbal[q, r, 1] = r1_u[n_idx] / sw_u[n_idx]
            s_unbal[q, r, 2] = r2_u[n_idx] / sw_u[n_idx]
        end
        n_unbal = M.fit_network!(f_unbal, OrthogonalGreedy(), s_unbal, tb_u, 2, 2, tanh)
        @test n_unbal == 2
        # worst measured 1.2 of the bound's unit (component 2, Float32) against a bound of 28;
        # without the refreshes component 2 is off by 9.2e6 to 6.6e7
        for d in 1:2
            @test correlation_error(f_unbal.correlations, f_unbal, d) ≤ correlation_bound(2)
        end
        @test !(correlation_error(unrefreshed_correlations(f_unbal, s_unbal, 2), f_unbal, 2) ≤
                correlation_bound(2))
        # zero component 1 with decaying component 2 checks per-component f.corr_scale[d];
        # worst measured 1.2, and 9.2e6 to 2.2e8 without the refreshes
        s_zero1 = copy(s_unbal)
        s_zero1[:, :, 1] .= zero(T)
        @test M.fit_network!(f_unbal, OrthogonalGreedy(), s_zero1, tb_u, 2, 2, tanh) == 2
        @test correlation_error(f_unbal.correlations, f_unbal, 2) ≤ correlation_bound(2)
        @test !(correlation_error(unrefreshed_correlations(f_unbal, s_zero1, 2), f_unbal, 2) ≤
                correlation_bound(2))
        # two consecutive >4x correlation drops of component 1 (component 2 is zero, so the
        # rank-1 updates of `D ≥ 2` run): step 1 triggers the first refresh and updates
        # f.corr_scale[1], so step 2 still triggers the second refresh. Measured 0, and 1.3e5
        # to 2.6e5 without the refreshes, against a bound of 28
        og_2r = OrthogonalGreedy(bias_interval = (-0.5, 0.5), Nw = 2, Nb = 2)
        f_2r = M.NetworkFit(T)
        M.fit_network!(f_2r, og_2r, zeros(T, qt_u, qx_u, 2), tb_u, 2, 2, tanh)
        tbl_2r, sw_2r = f_2r.table, f_2r.sqrt_weights
        k1 = argmax([norm(view(tbl_2r, :, k)) for k in axes(tbl_2r, 2)])
        q1 = tbl_2r[:, k1] ./ norm(view(tbl_2r, :, k1))
        k2 = argmax([k == k1 ? -one(T) :
                     norm(tbl_2r[:, k] .- dot(q1, view(tbl_2r, :, k)) .* q1)
                     for k in axes(tbl_2r, 2)])
        v2 = tbl_2r[:, k2] .- dot(q1, view(tbl_2r, :, k2)) .* q1
        q2 = v2 ./ norm(v2)
        k3 = argmax([k == k1 || k == k2 ? -one(T) :
                     norm(tbl_2r[:, k] .- dot(q1, view(tbl_2r, :, k)) .* q1 .-
                          dot(q2, view(tbl_2r, :, k)) .* q2)
                     for k in axes(tbl_2r, 2)])
        v3 = tbl_2r[:, k3] .- dot(q1, view(tbl_2r, :, k3)) .* q1 .-
             dot(q2, view(tbl_2r, :, k3)) .* q2
        q3 = v3 ./ norm(v3)
        r_2r = T(1.3) .* q1 .+ T(1.7e-2) .* q2 .+ T(1.1e-5) .* q3
        s_2r = zeros(T, qt_u, qx_u, 2)
        for q in 1:qt_u, r in 1:qx_u

            n_idx = (q - 1) * qx_u + r
            s_2r[q, r, 1] = r_2r[n_idx] / sw_2r[n_idx]
        end
        n_2r = M.fit_network!(f_2r, og_2r, s_2r, tb_u, 2, 2, tanh)
        @test n_2r == 2
        @test correlation_error(f_2r.correlations, f_2r, 1) ≤ correlation_bound(2)
        @test !(correlation_error(unrefreshed_correlations(f_2r, s_2r, 2), f_2r, 1) ≤
                correlation_bound(2))
        # zero allocations on warm repeat fits (with positive control; skipped where a run
        # forces `--check-bounds=yes`)
        if Base.JLOptions().check_bounds != 1
            alloc_ctrl(x) = (collect(x); @allocated collect(x))
            @test alloc_ctrl(w) > 0
            @test fit_allocations(w, ansatz, sample, c) == 0
            og_alloc = fit_network_allocations(f_2r, og_2r, s_2r, tb_u, 2, 2, tanh)
            @test og_alloc == 0
            @test fit_network_allocations(f20_1, OrthogonalGreedy(), s20_1,
                c20.ansatz.tabulation, 20, 1, M.activation_function(ans20)) == 0
        end
    end
end
