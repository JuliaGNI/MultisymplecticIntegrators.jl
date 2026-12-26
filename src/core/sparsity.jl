# Exact structural Jacobian sparsity patterns `P::SparseMatrixCSC{Bool, Int}` for the
# space-time Galerkin B-spline / co-moving spline families, the discontinuous cells of a
# `CellAnsatz`, the Preissmann box scheme (`LagrangianPDEProblem` and `MultisymplecticPDEProblem`),
# `EulerBoxScheme`, `GaussLegendreMRK`, and `LobattoIIIAIIIBMRK`.
# Dense ansätze (spatial ELM, fixed-boundary network) fall back to `nothing`
# so `initsolver` leaves their dense forward-mode Jacobian unchanged.

@inline is_coupled_density(::LagrangianDensity) = false
@inline is_coupled_density(::Any) = true

# For each trial basis index `c` in `1:axis.nbasis`, the sorted unique test basis indices `r`
# that share at least one quadrature point with `c` in `axis.index`.
function _axis_overlap(axis::AxisTabulation)
    nb = axis.nbasis
    adj = [Int[] for _ in 1:nb]
    q = nquadrature(axis)
    width = size(axis.index, 2)
    for pt in 1:q
        for l_c in 1:width
            c = axis.index[pt, l_c]
            c == 0 && continue
            list = adj[c]
            for l_r in 1:width
                r = axis.index[pt, l_r]
                r == 0 && continue
                push!(list, r)
            end
        end
    end
    for c in 1:nb
        sort!(adj[c])
        unique!(adj[c])
    end
    return adj
end

# For each multiplier row `p` in `axes(basis_mat, 1)`, the sorted unique basis indices `idx` of
# `axis` supported at quadrature points where `basis_mat[p, r]` is nonzero.
function _multiplier_overlap(basis_mat::AbstractMatrix, axis::AxisTabulation)
    nm = size(basis_mat, 1)
    adj = [Int[] for _ in 1:nm]
    nq = size(basis_mat, 2)
    width = size(axis.index, 2)
    for p in 1:nm
        list = adj[p]
        for r in 1:nq
            iszero(basis_mat[p, r]) && continue
            for l in 1:width
                idx = axis.index[r, l]
                idx == 0 && continue
                push!(list, idx)
            end
        end
        sort!(list)
        unique!(list)
    end
    return adj
end

# Collect `(coeff, coeff)` interior weak-form Jacobian entries into `(rows, cols)`.
# Trial time index is `a + shift` for `a in 1:nf`; test time index is `k in 1:nf`.
function _push_coeff_coeff!(rows::Vector{Int}, cols::Vector{Int},
        t_adj::Vector{Vector{Int}}, x_adj::Vector{Vector{Int}},
        nf::Int, nx::Int, D::Int, shift::Int, coupled::Bool)
    for d_c in 1:D
        d_range = coupled ? (1:D) : (d_c:d_c)
        for j_c in 1:nx
            x_rows = x_adj[j_c]
            for a in 1:nf
                col = free_index(a, j_c, d_c, nf, nx)
                t_rows = t_adj[a + shift]
                for d_r in d_range
                    for j_r in x_rows
                        for k in t_rows
                            k > nf && continue
                            push!(rows, free_index(k, j_r, d_r, nf, nx))
                            push!(cols, col)
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    slab_sparsity_pattern(method::SpaceTimeMethod, caches::CacheDict)

The exact structural Jacobian sparsity pattern `SparseMatrixCSC{Bool, Int}` of one step of
`method`, or `nothing` for dense ansätze where colored sparse differentiation gives no saving.
"""
slab_sparsity_pattern(::SpaceTimeMethod, ::CacheDict) = nothing

function slab_sparsity_pattern(
        method::SpaceTimeGalerkin{<:TensorBSplineAnsatz, <:CoefficientRestriction},
        caches::CacheDict)
    prob = caches.problem
    prob isa LagrangianPDEProblem || return nothing
    c = caches.cache
    a = ansatz(method)
    nt = ntime_functions(a)
    nf = nt - 1
    nx = nspace_functions(a)
    D = components(prob)
    n = nf * nx * D
    tab = c.ansatz.tabulation
    t_adj = _axis_overlap(tab.time)
    x_adj = _axis_overlap(tab.space)
    coupled = is_coupled_density(prob.density)
    rows = Int[]
    cols = Int[]
    _push_coeff_coeff!(rows, cols, t_adj, x_adj, nf, nx, D, 1, coupled)
    return sparse(rows, cols, trues(length(rows)), n, n, |)
end

function slab_sparsity_pattern(
        method::SpaceTimeGalerkin{<:TensorBSplineAnsatz, <:MultiplierCoupling},
        caches::CacheDict)
    prob = caches.problem
    prob isa LagrangianPDEProblem || return nothing
    c = caches.cache
    a = ansatz(method)
    nt = ntime_functions(a)
    nx = nspace_functions(a)
    D = components(prob)
    nfree = nt * nx * D
    data = c.coupling
    nλ = size(data.initial_multiplier, 1)
    nμ = size(data.boundary_basis, 1)
    n = nfree + (nλ + 2 * nμ) * D
    tab = c.ansatz.tabulation
    t_adj = _axis_overlap(tab.time)
    x_adj = _axis_overlap(tab.space)
    coupled = is_coupled_density(prob.density)
    rows = Int[]
    cols = Int[]
    # (coeff, coeff) interior weak-form block
    _push_coeff_coeff!(rows, cols, t_adj, x_adj, nt, nx, D, 0, coupled)

    tr = data.traces
    top_t = [k for k in 1:nt if !iszero(tr.top_test[k])]
    λ_adj = _multiplier_overlap(data.multiplier_basis, tab.space)
    for d in 1:D, p in 1:nλ

        m_idx = multiplier_index(nfree, D, nλ, nμ, :top, d, p)
        x_list = λ_adj[p]
        # (coeff, :top mult): top multiplier enters rows where `tr.top_test[k] != 0`
        for j in x_list, k in top_t

            push!(rows, free_index(k, j, d, nt, nx))
            push!(cols, m_idx)
        end
        # (:top mult, coeff): bottom trace constraint reads `coeffs[1, j, d]`
        for j in x_list
            push!(rows, m_idx)
            push!(cols, free_index(1, j, d, nt, nx))
        end
    end

    if nμ > 0
        left_x = [j for j in 1:nx if !iszero(tr.left_space[j])]
        right_x = [j for j in 1:nx if !iszero(tr.right_space[j])]
        μ_adj = _multiplier_overlap(data.boundary_basis, boundary_time_tabulation(c.ansatz))
        for d in 1:D, p in 1:nμ

            t_list = μ_adj[p]
            m_left = multiplier_index(nfree, D, nλ, nμ, :left, d, p)
            m_right = multiplier_index(nfree, D, nλ, nμ, :right, d, p)
            for j in left_x, k in t_list

                idx = free_index(k, j, d, nt, nx)
                push!(rows, idx)
                push!(cols, m_left)
                push!(rows, m_left)
                push!(cols, idx)
            end
            for j in right_x, k in t_list

                idx = free_index(k, j, d, nt, nx)
                push!(rows, idx)
                push!(cols, m_right)
                push!(rows, m_right)
                push!(cols, idx)
            end
        end
    end
    return sparse(rows, cols, trues(length(rows)), n, n, |)
end

function slab_sparsity_pattern(
        method::SpaceTimeGalerkin{<:TensorBSplineAnsatz, <:HardConstraintLifting},
        caches::CacheDict)
    prob = caches.problem
    prob isa LagrangianPDEProblem || return nothing
    c = caches.cache
    a = ansatz(method)
    nt = ntime_functions(a)
    nx = nspace_functions(a)
    D = components(prob)
    n = nt * nx * D
    tab = c.ansatz.tabulation
    t_adj = _axis_overlap(tab.time)
    x_adj = _axis_overlap(tab.space)
    coupled = is_coupled_density(prob.density)
    rows = Int[]
    cols = Int[]
    _push_coeff_coeff!(rows, cols, t_adj, x_adj, nt, nx, D, 0, coupled)

    # `lifting_bottom_value` reads every time row `i` with `φ₀[i] != 0` (`i = 1` for clamped
    # B-splines) and subtracts its projection at all time nodes `q`, coupling column `i` to all
    # test rows `k in 1:nt` across spatially overlapping `(j_r, j_c)`.
    # (`HardConstraintLifting` requires `x_boundary = Dirichlet()` on `TensorBSplineAnsatz`,
    # so the endpoint basis values `ψa` and `ψb` vanish identically.)
    tb = first(bases(basis(a)))
    t₀ = zero(first(xspan(a)))
    φ₀ = [evaluate(tb, i, t₀) for i in 1:nt]

    for d_c in 1:D
        d_range = coupled ? (1:D) : (d_c:d_c)
        for j_c in 1:nx
            x_rows = x_adj[j_c]
            for a_col in 1:nt
                iszero(φ₀[a_col]) && continue
                col = free_index(a_col, j_c, d_c, nt, nx)
                for d_r in d_range, j_r in x_rows, k in 1:nt
                    push!(rows, free_index(k, j_r, d_r, nt, nx))
                    push!(cols, col)
                end
            end
        end
    end
    return sparse(rows, cols, trues(length(rows)), n, n, |)
end

function slab_sparsity_pattern(
        method::SpaceTimeGalerkin{<:CoMovingSplineAnsatz, <:CoefficientRestriction},
        caches::CacheDict)
    prob = caches.problem
    prob isa LagrangianPDEProblem || return nothing
    c = caches.cache
    a = ansatz(method)
    nt = ntime_functions(a)
    nf = nt - 1
    nx = nspace_functions(a)
    D = components(prob)
    s_offset = nf * nx * D
    n = s_offset + nf
    tab = c.ansatz.tabulation
    t_adj = _axis_overlap(tab.time)
    x_adj = _axis_overlap(tab.space)
    coupled = is_coupled_density(prob.density)
    rows = Int[]
    cols = Int[]
    # (c, c) periodic spline block
    _push_coeff_coeff!(rows, cols, t_adj, x_adj, nf, nx, D, 1, coupled)
    # (c, s) border columns, (s, c) border rows, and (s, s) corner
    for a_col in 1:nf
        s_col = s_offset + a_col
        t_rows = t_adj[a_col + 1]
        for k in t_rows
            k > nf && continue
            s_row = s_offset + k
            # (s, s)
            push!(rows, s_row)
            push!(cols, s_col)
            # (c, s) and (s, c)
            for d in 1:D, j in 1:nx

                push!(rows, free_index(k, j, d, nf, nx))
                push!(cols, s_col)
                push!(rows, s_row)
                push!(cols, free_index(a_col, j, d, nf, nx))
            end
        end
    end
    return sparse(rows, cols, trues(length(rows)), n, n, |)
end

# The functions of a cell with each other, and with the multipliers of its four faces in both
# directions. The multiplier of the bottom face is the datum of the slab and no unknown.
function slab_sparsity_pattern(
        method::SpaceTimeGalerkin{<:CellAnsatz, FaceMultipliers}, ::CacheDict)
    a, c = ansatz(method), coupling(method)
    n, N, m, s = cell_functions(a), a.ncells, c.m, c.s
    rows = Int[]
    cols = Int[]
    for k in 1:N
        before = mod1(k - 1, N)
        cell = ((k - 1) * n) .+ (1:n)
        top = (n * N + (k - 1) * m) .+ (1:m)
        right = ((n + m) * N + (k - 1) * s) .+ (1:s)
        left = ((n + m) * N + (before - 1) * s) .+ (1:s)
        for col in cell
            append!(rows, cell)
            append!(cols, fill(col, n))
            for face in (top, right, left), row in face

                append!(rows, (row, col))
                append!(cols, (col, row))
            end
        end
    end
    nunk = (n + m + s) * N
    return sparse(rows, cols, trues(length(rows)), nunk, nunk, |)
end

function _ms_box_sparsity_pattern(c::MultisymplecticBoxCache)
    N, n, r_L = c.N, c.n, c.r_L
    bs = n + r_L
    nunk = N * bs
    nnz_est = N * (n * n + 3 * n * r_L + 2 * r_L)
    rows = Int[]
    cols = Int[]
    sizehint!(rows, nnz_est)
    sizehint!(cols, nnz_est)
    for j in 1:N
        off = (j - 1) * bs
        j_next = mod1(j + 1, N)
        off_next = (j_next - 1) * bs
        # Cell PDE rows vs Z_j
        for col in 1:n, row in 1:n

            push!(rows, off + row)
            push!(cols, off + col)
        end
        # Cell PDE rows vs b_j and b_{j+1}
        for m in 1:r_L, row in 1:n

            push!(rows, off + row)
            push!(cols, off + n + m)
            push!(rows, off + row)
            push!(cols, off_next + n + m)
        end
        # Spatial face continuity rows vs Z_j, b_j, and b_{j+1}
        for m in 1:r_L
            r_face = off + n + m
            for col in 1:n
                push!(rows, r_face)
                push!(cols, off + col)
            end
            push!(rows, r_face)
            push!(cols, off + n + m)
            push!(rows, r_face)
            push!(cols, off_next + n + m)
        end
    end
    return sparse(rows, cols, trues(length(rows)), nunk, nunk, |)
end

function slab_sparsity_pattern(::BoxScheme, caches::CacheDict)
    prob = caches.problem
    if prob isa MultisymplecticPDEProblem
        return _ms_box_sparsity_pattern(caches.cache)
    end
    prob isa LagrangianPDEProblem || return nothing
    bg = box_grid(prob)
    nx, D, nunk = bg.nx, bg.D, bg.unknowns
    rows_per_comp = 3 * (nx - 1)
    coupled = is_coupled_density(prob.density)
    nnz_est = (12 + 2 * (coupled ? D : 1)) * D * (nx - 1)
    rows = Int[]
    cols = Int[]
    sizehint!(rows, nnz_est)
    sizehint!(cols, nnz_est)
    for j in 1:(nx - 1)
        for d in 1:D
            offset = (d - 1) * rows_per_comp
            r1 = offset + 3 * (j - 1) + 1
            r2 = r1 + 1
            r3 = r1 + 2
            # Row 1: v_d(j), v_d(j+1), w_d(j), w_d(j+1), and u_e(j), u_e(j+1)
            if j > 1
                push!(rows, r1)
                push!(cols, box_v_index(d, j, nx))
            end
            push!(rows, r1)
            push!(cols, box_v_index(d, j + 1, nx))
            push!(rows, r1)
            push!(cols, box_w_index(d, j, nx))
            push!(rows, r1)
            push!(cols, box_w_index(d, j + 1, nx))
            e_range = coupled ? (1:D) : (d:d)
            for e in e_range
                if j > 1
                    push!(rows, r1)
                    push!(cols, box_u_index(e, j, nx))
                end
                if j + 1 < nx
                    push!(rows, r1)
                    push!(cols, box_u_index(e, j + 1, nx))
                end
            end
            # Row 2: u_d(j), u_d(j+1), v_d(j), v_d(j+1)
            if j > 1
                push!(rows, r2)
                push!(cols, box_u_index(d, j, nx))
                push!(rows, r2)
                push!(cols, box_v_index(d, j, nx))
            end
            if j + 1 < nx
                push!(rows, r2)
                push!(cols, box_u_index(d, j + 1, nx))
            end
            push!(rows, r2)
            push!(cols, box_v_index(d, j + 1, nx))
            # Row 3: u_d(j), u_d(j+1), w_d(j), w_d(j+1)
            if j > 1
                push!(rows, r3)
                push!(cols, box_u_index(d, j, nx))
            end
            if j + 1 < nx
                push!(rows, r3)
                push!(cols, box_u_index(d, j + 1, nx))
            end
            push!(rows, r3)
            push!(cols, box_w_index(d, j, nx))
            push!(rows, r3)
            push!(cols, box_w_index(d, j + 1, nx))
        end
    end
    return sparse(rows, cols, trues(length(rows)), nunk, nunk, |)
end

function slab_sparsity_pattern(::EulerBoxScheme, caches::CacheDict)
    prob = caches.problem
    prob isa MultisymplecticPDEProblem || return nothing
    c = caches.cache
    N, n = c.N, c.n
    nunk = N * n
    has_L = any(!iszero, prob.L)
    nnz_est = (has_L ? 3 : 1) * N * n * n
    rows = Int[]
    cols = Int[]
    sizehint!(rows, nnz_est)
    sizehint!(cols, nnz_est)
    for j in 1:N
        off = (j - 1) * n
        j_prev = mod1(j - 1, N)
        j_next = mod1(j + 1, N)
        off_prev = (j_prev - 1) * n
        off_next = (j_next - 1) * n
        for col in 1:n, row in 1:n

            push!(rows, off + row)
            push!(cols, off + col)
            if has_L
                push!(rows, off + row)
                push!(cols, off_prev + col)
                push!(rows, off + row)
                push!(cols, off_next + col)
            end
        end
    end
    return sparse(rows, cols, trues(length(rows)), nunk, nunk, |)
end

function slab_sparsity_pattern(::GaussLegendreMRK, caches::CacheDict)
    prob = caches.problem
    prob isa MultisymplecticPDEProblem || return nothing
    c = caches.cache
    N, n, s, r, r_L = c.N, c.n, c.s, c.r, c.r_L
    bs = s * r * n + s * r_L
    nunk = N * bs
    nnz_est = N *
              (s * r * (s + (r_L > 0 ? r : 0)) * n * n + 3 * s * r * n * r_L + 2 * s * r_L)
    rows = Int[]
    cols = Int[]
    sizehint!(rows, nnz_est)
    sizehint!(cols, nnz_est)
    for j in 1:N
        off = (j - 1) * bs
        j_next = mod1(j + 1, N)
        off_next = (j_next - 1) * bs
        for i in 1:s
            b_off = off + s * r * n + (i - 1) * r_L
            bn_off = off_next + s * r * n + (i - 1) * r_L
            for m in 1:r
                z_off = off + ((i - 1) * r + (m - 1)) * n
                # Cell PDE rows vs Z_{j, i', m} (time coupling + local Hessian)
                for ip in 1:s
                    zip_off = off + ((ip - 1) * r + (m - 1)) * n
                    for col in 1:n, row in 1:n

                        push!(rows, z_off + row)
                        push!(cols, zip_off + col)
                    end
                end
                # Cell PDE rows vs Z_{j, i, m'} and b_{j, i} (spatial coupling when r_L > 0)
                if r_L > 0
                    for mp in 1:r
                        mp == m && continue
                        zmp_off = off + ((i - 1) * r + (mp - 1)) * n
                        for col in 1:n, row in 1:n

                            push!(rows, z_off + row)
                            push!(cols, zmp_off + col)
                        end
                    end
                    for q in 1:r_L, row in 1:n

                        push!(rows, z_off + row)
                        push!(cols, b_off + q)
                    end
                end
            end
            # Spatial face continuity rows vs Z_{j, i, m'}, b_{j, i}, and b_{j+1, i}
            if r_L > 0
                for q in 1:r_L
                    r_face = b_off + q
                    push!(rows, r_face)
                    push!(cols, b_off + q)
                    push!(rows, r_face)
                    push!(cols, bn_off + q)
                    for mp in 1:r
                        zmp_off = off + ((i - 1) * r + (mp - 1)) * n
                        for col in 1:n
                            push!(rows, r_face)
                            push!(cols, zmp_off + col)
                        end
                    end
                end
            end
        end
    end
    return sparse(rows, cols, trues(length(rows)), nunk, nunk, |)
end

function slab_sparsity_pattern(::LobattoIIIAIIIBMRK, caches::CacheDict)
    prob = caches.problem
    prob isa MultisymplecticPDEProblem || return nothing
    c = caches.cache
    N, M, n, s, r, p_K, p_L, n_w = c.N, c.M, c.n, c.s, c.r, c.p_K, c.p_L, c.n_w
    st_iq = n + 2 * p_K
    off_bP = s * M * st_iq
    nunk = off_bP + N * s * p_L
    rows = Int[]
    cols = Int[]
    sizehint!(rows, nunk * 16)

    # 1. Node-local equations (`V_L^⊥`-PDE + time Lobatto IIIA/IIIB stage equations)
    for q in 1:M, i in 1:s

        base = ((q - 1) * s + (i - 1)) * st_iq
        kQ_off = base + n_w
        kP_off = base + n_w + p_K
        lP_off = base + n_w + 2 * p_K

        # V_L^⊥-PDE vs w_{i, q}, k_{Q; i, q}, k_{P; i, q}, l_{P; i, q}
        for col in 1:n_w, row in 1:n_w

            push!(rows, base + row)
            push!(cols, base + col)
        end
        for col in 1:p_K, row in 1:n_w

            push!(rows, base + row)
            push!(cols, kQ_off + col)
            push!(rows, base + row)
            push!(cols, kP_off + col)
        end
        for col in 1:p_L, row in 1:n_w

            push!(rows, base + row)
            push!(cols, lP_off + col)
        end

        # Time stage rows vs w_{i, q} and k_{Q/P; i', q}
        for col in 1:p_K
            for row in 1:n_w
                push!(rows, kQ_off + col)
                push!(cols, base + row)
                push!(rows, kP_off + col)
                push!(cols, base + row)
            end
            for ip in 1:s
                bp = ((q - 1) * s + (ip - 1)) * st_iq
                push!(rows, kQ_off + col)
                push!(cols, bp + n_w + col)
                push!(rows, kP_off + col)
                push!(cols, bp + n_w + p_K + col)
            end
        end
    end

    # 2. Spatial cell couplings when `p_L > 0`
    if p_L > 0
        for j in 1:N, i in 1:s

            j_next = mod1(j + 1, N)
            bP_off = off_bP + ((j - 1) * s + (i - 1)) * p_L
            bPn_off = off_bP + ((j_next - 1) * s + (i - 1)) * p_L

            # Cell stage `Z_{i, j, m}` couples node `q` PDE rows to `b_{P; j, i}` and `l_{P; i, qp}`
            for m in 1:r
                q = _lobatto_node_index(j, m, N, r, p_L)
                base_iq = ((q - 1) * s + (i - 1)) * st_iq
                for col in 1:p_L, row in 1:n_w

                    push!(rows, base_iq + row)
                    push!(cols, bP_off + col)
                end
                for kp in 1:r
                    qp = _lobatto_node_index(j, kp, N, r, p_L)
                    lp_off = ((qp - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                    for col in 1:p_L, row in 1:n_w

                        push!(rows, base_iq + row)
                        push!(cols, lp_off + col)
                    end
                end
            end

            # Space Lobatto IIIA stage rows (`m = 2:r`) vs all cell `w`, `b_{P; j, i}`, and cell `l_P`
            for m in 2:r
                q_slot = _lobatto_node_index(j, m - 1, N, r, p_L)
                slot_off = ((q_slot - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                for mp in 1:r
                    qp = _lobatto_node_index(j, mp, N, r, p_L)
                    base_qp = ((qp - 1) * s + (i - 1)) * st_iq
                    lp_off = base_qp + n_w + 2 * p_K
                    for col in 1:n_w, row in 1:p_L

                        push!(rows, slot_off + row)
                        push!(cols, base_qp + col)
                    end
                    for col in 1:p_L, row in 1:p_L

                        push!(rows, slot_off + row)
                        push!(cols, lp_off + col)
                    end
                end
                for col in 1:p_L, row in 1:p_L

                    push!(rows, slot_off + row)
                    push!(cols, bP_off + col)
                end
            end

            # Space Lobatto IIIB face continuity rows vs `b_{P; j, i}`, `b_{P; j+1, i}`, and cell `l_P`
            for col in 1:p_L
                r_face = bP_off + col
                push!(rows, r_face)
                push!(cols, bP_off + col)
                push!(rows, r_face)
                push!(cols, bPn_off + col)
                for mp in 1:r
                    qp = _lobatto_node_index(j, mp, N, r, p_L)
                    lp_off = ((qp - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                    push!(rows, r_face)
                    push!(cols, lp_off + col)
                end
            end
        end
    end
    return sparse(rows, cols, trues(length(rows)), nunk, nunk, |)
end
