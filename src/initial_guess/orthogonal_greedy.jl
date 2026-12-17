"""The workspace of one fit: its dictionary, the table of that dictionary at the slab's nodes, the
buffers of the selection, and the method whose parameters built them, at the element type `ST`
that the dictionary is built in."""
mutable struct NetworkFit{ST}
    method::Union{Nothing, OrthogonalGreedy{ST}}
    atoms::Matrix{ST}
    table::Matrix{ST}
    chosen::Matrix{ST}
    gram::Matrix{ST}
    correlations::Matrix{ST}
    residual::Matrix{ST}
    coefficients::Matrix{ST}
    sqrt_weights::Vector{ST}
    atom_proj::Vector{ST}
    corr_scale::Vector{ST}
    selected::Vector{Int}
    taken::Vector{Bool}
end

function NetworkFit(::Type{ST}) where {ST}
    NetworkFit{ST}(
        nothing, (zeros(ST, 0, 0) for _ in 1:7)..., ST[], ST[], ST[], Int[], Bool[])
end

"""
    greedy_atoms(method::OrthogonalGreedy, ::Type{T})

The dictionary of the fit, as `(w₁, w₂, b)` rows of precision `T`: `Nw + 1` directions of equal
angle on the half-open circle `[0, 2π)`, crossed with `Nb + 1` biases over `bias_interval`. The
grid is half-open, so no direction is repeated and every direction of the circle appears once.
"""
function greedy_atoms(method::OrthogonalGreedy, ::Type{T}) where {T}
    nd, nb = method.Nw + 1, method.Nb + 1
    a, b = convert(T, method.bias_interval[1]), convert(T, method.bias_interval[2])
    atoms = Matrix{T}(undef, nd * nb, 3)
    for k in 1:(nd * nb)
        θ = 2 * T(π) * T((k - 1) ÷ nb) / T(nd)
        atoms[k, 1], atoms[k, 2] = cos(θ), sin(θ)
        atoms[k, 3] = a + (b - a) * T((k - 1) % nb) / T(nb - 1)
    end
    return atoms
end

"""Fit `S` atoms of `D` components to `sample` by the orthogonal greedy algorithm of
[`OrthogonalGreedy`](@ref), in place throughout, and return the number of atoms taken: the
dictionary and its table are built only when the sizes or the method's parameters change, a fit
after that allocates nothing, and an atom shorter than `√eps` adds no rank. `coefficients` leaves
the triangular solve of the fit's Gram matrix, that is the output weights of the atoms taken."""
function fit_network!(f::NetworkFit{ST}, method::OrthogonalGreedy,
        sample::AbstractArray{ST, 3}, tabulation::SlabTabulation, S::Integer, D::Integer,
        activation) where {ST}
    t, x = tabulation.time, tabulation.space
    qt, qx = nquadrature(t), nquadrature(x)
    m, N = (method.Nw + 1) * (method.Nb + 1), qt * qx
    key, old = OrthogonalGreedy{ST}(method), f.method
    # the ends compare by value: a `BigFloat` end is a new object at every conversion
    if old === nothing ||
       (old.bias_interval, old.Nw, old.Nb) != (key.bias_interval, key.Nw, key.Nb) ||
       size(f.table) != (N, m) || size(f.chosen, 2) != S || size(f.residual, 2) != D
        f.atoms, f.selected, f.taken = greedy_atoms(key, ST), zeros(Int, S), falses(m)
        f.table, f.chosen = zeros(ST, N, m), zeros(ST, N, S)
        f.gram, f.residual = zeros(ST, S, S), zeros(ST, N, D)
        f.coefficients, f.correlations = zeros(ST, S, D), zeros(ST, m, D)
        f.sqrt_weights, f.atom_proj, f.corr_scale = zeros(ST, N), zeros(ST, m), zeros(ST, D)
        for q in 1:qt, r in 1:qx

            f.sqrt_weights[(q - 1) * qx + r] = sqrt(t.weight[q] * x.weight[r])
        end
        for k in 1:m
            w1, w2, b = f.atoms[k, 1], f.atoms[k, 2], f.atoms[k, 3]
            for q in 1:qt, r in 1:qx

                n = (q - 1) * qx + r
                f.table[n, k] = f.sqrt_weights[n] *
                                activation(w1 * t.node[q] + w2 * x.node[r] + b)
            end
        end
    end
    f.method = key
    for d in 1:D, q in 1:qt, r in 1:qx
        n = (q - 1) * qx + r
        f.residual[n, d] = f.sqrt_weights[n] * sample[q, r, d]
    end
    fill!(f.taken, false)
    mul!(f.correlations, transpose(f.table), f.residual)
    for d in 1:D
        s_d = zero(ST)
        for a in 1:m
            s_d = max(s_d, abs(f.correlations[a, d]))
        end
        f.corr_scale[d] = s_d
    end
    s = 0
    while s < S
        best, k = zero(ST), 0
        for d in 1:D, a in 1:m

            f.taken[a] && continue
            abs(f.correlations[a, d]) > best && ((k, best) = (a, abs(f.correlations[a, d])))
        end
        iszero(best) && break
        f.taken[k] = true
        column = view(f.chosen, :, s + 1)
        copyto!(column, view(f.table, :, k))
        norm2 = sum(abs2, column)
        for j in 1:s
            f.gram[j, s + 1] = dot(view(f.chosen, :, j), column)
            axpy!(-f.gram[j, s + 1], view(f.chosen, :, j), column)
        end
        gain2 = sum(abs2, column)
        gain2 > eps(ST) * norm2 || continue
        gain, s = sqrt(gain2), s + 1
        f.selected[s], f.gram[s, s] = k, gain
        rdiv!(column, gain)
        for d in 1:D
            f.coefficients[s, d] = dot(column, view(f.residual, :, d))
            axpy!(-f.coefficients[s, d], column, view(f.residual, :, d))
        end
        # One component: the product with the residual costs one `m × N` product, as the
        # projection of the rank-1 update does, so it is taken directly and nothing drifts.
        if D == 1
            mul!(f.correlations, transpose(f.table), f.residual)
            continue
        end
        mul!(f.atom_proj, transpose(f.table), column)
        for d in 1:D
            c = -f.coefficients[s, d]
            cur_max = zero(ST)
            for a in 1:m
                val = f.correlations[a, d] + c * f.atom_proj[a]
                f.correlations[a, d] = val
                if !f.taken[a]
                    cur_max = max(cur_max, abs(val))
                end
            end
            # Each rank-1 update rounds with an error of order `eps(ST) * corr_scale[d]`, the
            # largest untaken peak since the last refresh, while the correlations shrink with
            # the residual. A refresh from the residual once the untaken peak falls below
            # `corr_scale[d] / 4` bounds that error, relative to the peak that picks the next
            # atom, at 4 times its size relative to `corr_scale[d]`, for one product per
            # fourfold drop of the peak. In units of eps(ST) ‖r_d‖ max_a ‖t_a‖, the greedy tests
            # measure an error of at most 1.2 with the refresh and 2.6e3 to 2.2e8 without it.
            if cur_max < f.corr_scale[d] / 4
                mul!(view(f.correlations, :, d), transpose(f.table), view(f.residual, :, d))
                s_d = zero(ST)
                for a in 1:m
                    f.taken[a] && continue
                    s_d = max(s_d, abs(f.correlations[a, d]))
                end
                f.corr_scale[d] = s_d
            else
                f.corr_scale[d] = max(f.corr_scale[d], cur_max)
            end
        end
    end
    ldiv!(UpperTriangular(view(f.gram, 1:s, 1:s)), view(f.coefficients, 1:s, :))
    return s
end
