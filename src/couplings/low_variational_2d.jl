function SpaceTimeGalerkin(ansatz::LowFlowMap2DAnsatz,
        coupling::LowVariationalCoupling = LowVariationalCoupling();
        initial_guess::SlabInitialGuess = Continuation(),
        linear_solver::Bool = false)
    return SpaceTimeGalerkin{typeof(ansatz), typeof(coupling), typeof(initial_guess)}(
        ansatz, coupling, initial_guess, linear_solver)
end

function integrate(::LowVlasov2DProblem, ansatz::LowFlowMap2DAnsatz; kwargs...)
    throw(ArgumentError("$(nameof(typeof(ansatz))) is an ansatz, not a method; " *
                        "integrate with SpaceTimeGalerkin(ansatz)"))
end

function integrate(::LowVlasov2DProblem,
        method::SpaceTimeGalerkin{<:LowFlowMap2DAnsatz, <:SlabCoupling};
        kwargs...)
    throw(ArgumentError("$(nameof(typeof(coupling(method)))) cannot pair with a " *
                        "LowFlowMap2DAnsatz; use LowVariationalCoupling()"))
end

function _check_low_2d_compatibility(problem::LowVlasov2DProblem{TP},
        ansatz::LowFlowMap2DAnsatz{TA}) where {TP, TA}
    TP === TA || throw(ArgumentError(
        "problem element type $TP does not match ansatz element type $TA"))
    xspan(problem) == xspan(ansatz) || throw(ArgumentError(
        "problem xspan $(xspan(problem)) does not match ansatz xspan $(xspan(ansatz))"))
    vspan(problem) == vspan(ansatz) || throw(ArgumentError(
        "problem vspan $(vspan(problem)) does not match ansatz vspan $(vspan(ansatz))"))
    return nothing
end

# Initialise 4D phase-space characteristics and normalised non-negative Liouville weights.
function _seed_low_2d_particles(problem::LowVlasov2DProblem{T},
        a::LowFlowMap2DAnsatz{T}) where {T <: AbstractFloat}
    (xa, xb), (ya, yb) = xspan(problem)
    (vxa, vxb), (vya, vyb) = vspan(problem)
    Lx = xb - xa
    Ly = yb - ya
    Lvx = vxb - vxa
    Lvy = vyb - vya
    vx_mid = T(0.5) * (vxa + vxb)
    vy_mid = T(0.5) * (vya + vyb)
    vx_half = T(0.5) * Lvx
    vy_half = T(0.5) * Lvy
    beta = a.velocity_stretch
    sinh_beta = iszero(beta) ? one(T) : sinh(beta)
    p = parameters(problem)

    nxp, nyp, nvxp, nvyp = a.nparticles
    np = nxp * nyp * nvxp * nvyp
    X = Vector{T}(undef, np)
    Y = Vector{T}(undef, np)
    Vx = Vector{T}(undef, np)
    Vy = Vector{T}(undef, np)
    w = Vector{T}(undef, np)

    if a.seeding === :tensor
        dx0 = Lx / convert(T, nxp)
        dy0 = Ly / convert(T, nyp)
        inv_nvx = inv(convert(T, nvxp))
        inv_nvy = inv(convert(T, nvyp))
        idx = 0
        @inbounds for ix in 1:nxp
            x0 = xa + (convert(T, ix) - T(0.5)) * dx0
            for iy in 1:nyp
                y0 = ya + (convert(T, iy) - T(0.5)) * dy0
                for ivx in 1:nvxp
                    vx0, dvx = _map_velocity(
                        (convert(T, ivx) - T(0.5)) * inv_nvx, vxa, Lvx, vx_mid, vx_half,
                        beta, sinh_beta)
                    for ivy in 1:nvyp
                        vy0, dvy = _map_velocity(
                            (convert(T, ivy) - T(0.5)) * inv_nvy, vya, Lvy, vy_mid, vy_half,
                            beta, sinh_beta)
                        fval = convert(T, problem.initial_distribution(x0, y0, vx0, vy0, p))
                        (isfinite(fval) && fval ≥ zero(T)) || throw(ArgumentError(
                            "initial_distribution must be finite and non-negative, got $fval"))
                        idx += 1
                        X[idx] = x0
                        Y[idx] = y0
                        Vx[idx] = vx0
                        Vy[idx] = vy0
                        w[idx] = fval * dx0 * dy0 * dvx * inv_nvx * dvy * inv_nvy
                    end
                end
            end
        end
    else
        # Reflection-paired 4D Halton low-discrepancy sequence (bases 2, 3, 5, 7)
        nhalf = np ÷ 2
        inv_np = inv(convert(T, np))
        @inbounds for i in 1:nhalf
            ux = _radical_inverse(i, 2, T)
            uy = _radical_inverse(i, 3, T)
            uvx = _radical_inverse(i, 5, T)
            uvy = _radical_inverse(i, 7, T)
            x1 = xa + ux * Lx
            x2 = xa + (one(T) - ux) * Lx
            y1 = ya + uy * Ly
            y2 = ya + (one(T) - uy) * Ly
            vx1, dvx = _map_velocity(uvx, vxa, Lvx, vx_mid, vx_half, beta, sinh_beta)
            vy1, dvy = _map_velocity(uvy, vya, Lvy, vy_mid, vy_half, beta, sinh_beta)
            vx2 = T(2) * vx_mid - vx1
            vy2 = T(2) * vy_mid - vy1
            vol = Lx * Ly * dvx * dvy * inv_np
            f1 = convert(T, problem.initial_distribution(x1, y1, vx1, vy1, p))
            (isfinite(f1) && f1 ≥ zero(T)) || throw(ArgumentError(
                "initial_distribution must be finite and non-negative, got $f1"))
            f2 = convert(T, problem.initial_distribution(x2, y2, vx2, vy2, p))
            (isfinite(f2) && f2 ≥ zero(T)) || throw(ArgumentError(
                "initial_distribution must be finite and non-negative, got $f2"))
            j = 2 * i - 1
            X[j] = x1
            Y[j] = y1
            Vx[j] = vx1
            Vy[j] = vy1
            w[j] = f1 * vol
            X[j + 1] = x2
            Y[j + 1] = y2
            Vx[j + 1] = vx2
            Vy[j + 1] = vy2
            w[j + 1] = f2 * vol
        end
    end

    sum_w = sum(w)
    sum_w > zero(T) || throw(ArgumentError(
        "initial_distribution integrates to zero on xspan × vspan"))
    scale_w = (Lx * Ly) / sum_w
    @inbounds for i in eachindex(w)
        w[i] *= scale_w
    end
    return X, Y, Vx, Vy, w
end

struct _Low2DSpectralPoisson{T <: AbstractFloat, OPINV, OPFWD}
    op_inv::OPINV
    op_fwd::OPFWD
    b1_2d::Matrix{T}
    G::Matrix{T}
    Hat::Matrix{T}
end

struct _Low2DDensePoisson{T <: AbstractFloat}
    Mx::Matrix{T}
    Kx::Matrix{T}
    My::Matrix{T}
    Ky::Matrix{T}
    Ux::Matrix{T}
    Uy::Matrix{T}
    lam_x::Vector{T}
    lam_y::Vector{T}
    b1_2d::Matrix{T}
    inv_lam::Matrix{T}
    G::Matrix{T}
    Tmp::Matrix{T}
    Hat::Matrix{T}
end

function _build_low2d_poisson(a::LowFlowMap2DAnsatz{T}) where {T <: AbstractFloat}
    xbasis = a.xbasis
    ybasis = a.ybasis
    nx = nbasis(xbasis)
    ny = nbasis(ybasis)
    if _can_use_spectral_poisson(T, (xbasis, ybasis))
        Mhx, Khx, b1_x = _periodic_1d_circulant_eigen(a.xquadrature)
        Mhy, Khy, b1_y = _periodic_1d_circulant_eigen(a.yquadrature)
        b1_2d = b1_x * transpose(b1_y)
        nxh = nx ÷ 2 + 1
        σ_fwd = Matrix{T}(undef, nxh, ny)
        σ_inv = zeros(T, nxh, ny)
        @inbounds for j in 1:ny, i in 1:nxh

            lam = Khx[i] * Mhy[j] + Mhx[i] * Khy[j]
            σ_fwd[i, j] = lam
            if !(i == 1 && j == 1)
                σ_inv[i, j] = inv(lam)
            end
        end
        op_inv = SpectralOperator(σ_inv, (nx, ny))
        op_fwd = SpectralOperator(σ_fwd, (nx, ny))
        return _Low2DSpectralPoisson(op_inv, op_fwd, b1_2d, zeros(T, nx, ny),
            zeros(T, nx, ny))
    end
    Mx, Kx, b1_x, lam_x, Ux = _periodic_1d_poisson_eigen(a.xquadrature)
    My, Ky, b1_y, lam_y, Uy = _periodic_1d_poisson_eigen(a.yquadrature)
    b1_2d = b1_x * transpose(b1_y)
    # Each axis has one constant mode, its smallest eigenvalue, which is zero up to the rounding of
    # that axis's own spectrum. The eigenvalues of an axis scale as 1/L², so the constant mode is
    # set to zero per axis rather than cut by one threshold on the sum, which on a box with one
    # long axis would also cut that axis's lowest physical modes.
    for lam in (lam_x, lam_y)
        lam[argmin(lam)] = zero(T)
    end
    inv_lam = zeros(T, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx

        s = lam_x[i] + lam_y[j]
        if s > zero(T)
            inv_lam[i, j] = inv(s)
        end
    end
    return _Low2DDensePoisson(Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam,
        zeros(T, nx, ny), zeros(T, nx, ny), zeros(T, nx, ny))
end

# Deposit 2D particle weights onto tensor periodic B-splines and solve the zero-mean 2D Poisson
# equation `Kx * Phi * My + Mx * Phi * Ky = b1_2d - R` in place via Kronecker eigendecomposition.
# When `compute_residual` is false, skips the Gauss-residual products and returns `(T(0.5) * ep, zero(T))`.
function _low2d_deposit_and_poisson!(
        Phi::Matrix{T}, R::Matrix{T}, G::Matrix{T}, Tmp::Matrix{T}, Hat::Matrix{T},
        bx_vals::Vector{T}, by_vals::Vector{T}, xbasis, ybasis,
        Mx::Matrix{T}, Kx::Matrix{T}, My::Matrix{T}, Ky::Matrix{T},
        Ux::Matrix{T}, Uy::Matrix{T}, lam_x::Vector{T}, lam_y::Vector{T},
        b1_2d::Matrix{T}, inv_lam::Matrix{T},
        X::Vector{T}, Y::Vector{T}, w::Vector{T};
        compute_residual::Bool = true) where {T <: AbstractFloat}
    dx = degree(xbasis)
    dy = degree(ybasis)
    nx = size(Phi, 1)
    ny = size(Phi, 2)
    fill!(R, zero(T))
    @inbounds for p in eachindex(X, Y, w)
        jx0 = evaluate_all!(bx_vals, xbasis, X[p])
        jy0 = evaluate_all!(by_vals, ybasis, Y[p])
        wp = w[p]
        for ky in 0:dy
            iy = basis_index(ybasis, jy0 + ky)
            wvy = wp * by_vals[ky + 1]
            for kx in 0:dx
                ix = basis_index(xbasis, jx0 + kx)
                R[ix, iy] += wvy * bx_vals[kx + 1]
            end
        end
    end
    @inbounds for j in 1:ny, i in 1:nx

        G[i, j] = b1_2d[i, j] - R[i, j]
    end
    mul!(Tmp, transpose(Ux), G)
    mul!(Hat, Tmp, Uy)
    ep = zero(T)
    @inbounds for j in 1:ny, i in 1:nx

        il = inv_lam[i, j]
        ph = Hat[i, j] * il
        Hat[i, j] = ph
        if il > zero(T)
            ep += (lam_x[i] + lam_y[j]) * ph * ph
        end
    end
    mul!(Tmp, Ux, Hat)
    mul!(Phi, Tmp, transpose(Uy))
    if !compute_residual
        return T(0.5) * ep, zero(T)
    end
    # Exact discrete 2D Gauss residual ||Kx * Phi * My + Mx * Phi * Ky - G||_inf
    mul!(Tmp, Kx, Phi)
    mul!(Hat, Tmp, My)
    mul!(Tmp, Mx, Phi)
    mul!(Hat, Tmp, Ky, one(T), one(T))
    g_res = zero(T)
    @inbounds for j in 1:ny, i in 1:nx

        r = abs(Hat[i, j] - G[i, j])
        if r > g_res
            g_res = r
        end
    end
    return T(0.5) * ep, g_res
end

function _low2d_deposit_and_poisson!(
        Phi::Matrix{T}, R::Matrix{T}, bx_vals::Vector{T}, by_vals::Vector{T},
        xbasis, ybasis, poisson::_Low2DDensePoisson{T},
        X::Vector{T}, Y::Vector{T}, w::Vector{T};
        compute_residual::Bool = true) where {T <: AbstractFloat}
    return _low2d_deposit_and_poisson!(
        Phi, R, poisson.G, poisson.Tmp, poisson.Hat, bx_vals, by_vals, xbasis, ybasis,
        poisson.Mx, poisson.Kx, poisson.My, poisson.Ky, poisson.Ux, poisson.Uy,
        poisson.lam_x, poisson.lam_y, poisson.b1_2d, poisson.inv_lam, X, Y, w;
        compute_residual)
end

function _low2d_deposit_and_poisson!(
        Phi::Matrix{T}, R::Matrix{T}, bx_vals::Vector{T}, by_vals::Vector{T},
        xbasis, ybasis, poisson::_Low2DSpectralPoisson{T},
        X::Vector{T}, Y::Vector{T}, w::Vector{T};
        compute_residual::Bool = true) where {T <: AbstractFloat}
    dx = degree(xbasis)
    dy = degree(ybasis)
    fill!(R, zero(T))
    @inbounds for p in eachindex(X, Y, w)
        jx0 = evaluate_all!(bx_vals, xbasis, X[p])
        jy0 = evaluate_all!(by_vals, ybasis, Y[p])
        wp = w[p]
        for ky in 0:dy
            iy = basis_index(ybasis, jy0 + ky)
            wvy = wp * by_vals[ky + 1]
            for kx in 0:dx
                ix = basis_index(xbasis, jx0 + kx)
                R[ix, iy] += wvy * bx_vals[kx + 1]
            end
        end
    end
    return _low_nd_spectral_poisson_solve!(
        Phi, R, poisson.b1_2d, poisson.G, poisson.Hat,
        poisson.op_inv, poisson.op_fwd, compute_residual)
end

# Evaluate `∇ϕ(x, y) = (∂ₓϕ, ∂_yϕ)` at a single point with zero heap allocations.
@inline function _low2d_eval_grad_point!(
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, Phi::Matrix{T}, x::T, y::T) where {T <: AbstractFloat}
    dx = degree(xbasis)
    dy = degree(ybasis)
    jx0 = evaluate_all!(bx_vals, xbasis, x)
    evaluate_all!(dbx_vals, xbasis, x, 1)
    jy0 = evaluate_all!(by_vals, ybasis, y)
    evaluate_all!(dby_vals, ybasis, y, 1)
    gx = zero(T)
    gy = zero(T)
    @inbounds for ky in 0:dy
        iy = basis_index(ybasis, jy0 + ky)
        vyk = by_vals[ky + 1]
        dvyk = dby_vals[ky + 1]
        sx = zero(T)
        sgx = zero(T)
        for kx in 0:dx
            ix = basis_index(xbasis, jx0 + kx)
            pij = Phi[ix, iy]
            sx += pij * bx_vals[kx + 1]
            sgx += pij * dbx_vals[kx + 1]
        end
        gx += sgx * vyk
        gy += sx * dvyk
    end
    return gx, gy
end

# Exact 2D cell-split Gauss–Legendre line average of `∇ϕ` along `(x0, y0) → (x1, y1)`.
# Satisfies `(x1 - x0) * Fx + (y1 - y0) * Fy == ϕ(x1, y1) - ϕ(x0, y0)` to machine precision with
# zero heap allocations on both UniformMesh and GeneralMesh.
function _low2d_eval_grad_cellsplit!(
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, breaks_x::Vector{T}, breaks_y::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, Phi::Matrix{T},
        x0::T, y0::T, x1::T, y1::T,
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T) where {T <: AbstractFloat}
    dx = x1 - x0
    dy = y1 - y0
    # Each displacement is compared with the rounding of its own axis: a scale shared across
    # axes would take a move across a knot on a short axis for a stationary path.
    if abs(dx) ≤ T(16) * eps(T) * max(Lx, abs(x0), one(T)) &&
       abs(dy) ≤ T(16) * eps(T) * max(Ly, abs(y0), one(T))
        return _low2d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi,
            T(0.5) * (x0 + x1), T(0.5) * (y0 + y1))
    end

    ncx = length(breaks_x) - 1
    ncy = length(breaks_y) - 1

    cur_x = xa + mod(x0 - xa, Lx)
    if cur_x ≥ xb
        cur_x = xa
    end
    ix = clamp(searchsortedlast(breaks_x, cur_x), 1, ncx)

    cur_y = ya + mod(y0 - ya, Ly)
    if cur_y ≥ yb
        cur_y = ya
    end
    iy = clamp(searchsortedlast(breaks_y, cur_y), 1, ncy)
    # A start on a break with a negative direction enters the loop below with a zero-length first
    # sub-segment, which steps into the cell on the left.

    tau = zero(T)
    acc_x = zero(T)
    acc_y = zero(T)
    inf_T = typemax(T)
    @inbounds while tau < one(T)
        dtau_x = if dx > zero(T)
            (breaks_x[ix + 1] - cur_x) / dx
        elseif dx < zero(T)
            (cur_x - breaks_x[ix]) / (-dx)
        else
            inf_T
        end
        dtau_y = if dy > zero(T)
            (breaks_y[iy + 1] - cur_y) / dy
        elseif dy < zero(T)
            (cur_y - breaks_y[iy]) / (-dy)
        else
            inf_T
        end
        rem = one(T) - tau
        dtau = min(rem, dtau_x, dtau_y)
        if dtau > zero(T)
            half = T(0.5) * dtau
            mid = tau + half
            sx = zero(T)
            sy = zero(T)
            for q in eachindex(gl_xi, gl_w)
                tq = mid + half * gl_xi[q]
                gx, gy = _low2d_eval_grad_point!(
                    bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi,
                    x0 + tq * dx, y0 + tq * dy)
                wq = gl_w[q]
                sx += wq * gx
                sy += wq * gy
            end
            acc_x += half * sx
            acc_y += half * sy
        end
        tau_next = tau + dtau
        if tau_next ≥ one(T) - T(16) * eps(T) || dtau == rem
            break
        end
        hit_x = dtau == dtau_x
        hit_y = dtau == dtau_y
        tau = tau_next
        if hit_x
            if dx > zero(T)
                ix += 1
                if ix > ncx
                    ix = 1
                    cur_x = xa
                else
                    cur_x = breaks_x[ix]
                end
            else
                if ix == 1
                    ix = ncx
                    cur_x = xb
                else
                    cur_x = breaks_x[ix]
                    ix -= 1
                end
            end
        else
            cur_x += dtau * dx
        end
        if hit_y
            if dy > zero(T)
                iy += 1
                if iy > ncy
                    iy = 1
                    cur_y = ya
                else
                    cur_y = breaks_y[iy]
                end
            else
                if iy == 1
                    iy = ncy
                    cur_y = yb
                else
                    cur_y = breaks_y[iy]
                    iy -= 1
                end
            end
        else
            cur_y += dtau * dy
        end
    end
    return acc_x, acc_y
end

# Compute 2D kinetic energy and total momenta `(E_kin, P_x, P_y)` with zero allocations.
function _low2d_kinetic_and_momentum(
        w::Vector{T}, Vx::Vector{T}, Vy::Vector{T}) where {T <: AbstractFloat}
    ek = zero(T)
    px = zero(T)
    py = zero(T)
    @inbounds for p in eachindex(w, Vx, Vy)
        wp = w[p]
        vx = Vx[p]
        vy = Vy[p]
        ek += wp * (vx * vx + vy * vy)
        px += wp * vx
        py += wp * vy
    end
    return T(0.5) * ek, px, py
end

function _low2d_step_midpoint!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        Xb::Vector{T}, Yb::Vector{T}, Fx::Vector{T}, Fy::Vector{T},
        Phi::Matrix{T}, R::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, poisson::PO, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, h::T, tol::T, max_iters::Int, B0::T,
        record_step::Bool = true,
        need_final_phi::Bool = false) where {T <: AbstractFloat, PO}
    half_h = T(0.5) * h
    quarter_h2 = T(0.25) * h * h
    # Electron charge q = -1: v̇_x = ∂_x ϕ - B0 v_y, v̇_y = ∂_y ϕ + B0 v_x.
    # Midpoint Lorentz solve: (I - α J) v̄ = v₀ + (h/2) f with α = -(h/2) B0, J = [0 1; -1 0].
    α = -half_h * B0
    c_rot = inv(one(T) + α * α)
    @inbounds for p in eachindex(X, Y, Vx, Vy, Xb, Yb, Fx, Fy)
        vbx0 = c_rot * (Vx[p] + α * Vy[p])
        vby0 = c_rot * (Vy[p] - α * Vx[p])
        Xb[p] = X[p] + half_h * vbx0
        Yb[p] = Y[p] + half_h * vby0
        Fx[p] = zero(T)
        Fy[p] = zero(T)
    end
    iters = 0
    step_conv = false
    for k in 1:max_iters
        iters = k
        _low2d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, xbasis, ybasis, poisson, Xb, Yb, w;
            compute_residual = false)
        # The change of the displacement X̄ - X is `h²/4` times the change of ∇ϕ̄ passed through
        # the Lorentz solve, which carries no rounding of `|X|`, so the test stays meaningful far
        # from the origin.
        max_diff = zero(T)
        @inbounds for p in eachindex(X, Y, Vx, Vy, Xb, Yb, Fx, Fy)
            fx, fy = _low2d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi, Xb[p], Yb[p])
            dfx = fx - Fx[p]
            dfy = fy - Fy[p]
            d = quarter_h2 * c_rot * max(abs(dfx + α * dfy), abs(dfy - α * dfx))
            if d > max_diff
                max_diff = d
            end
            Fx[p] = fx
            Fy[p] = fy
            rx = Vx[p] + half_h * fx
            ry = Vy[p] + half_h * fy
            Xb[p] = X[p] + half_h * c_rot * (rx + α * ry)
            Yb[p] = Y[p] + half_h * c_rot * (ry - α * rx)
        end
        if max_diff ≤ tol
            step_conv = true
            break
        end
    end
    return _low2d_midpoint_finish!(
        X, Y, Vx, Vy, Xb, Yb, Phi, R, bx_vals, dbx_vals, by_vals, dby_vals,
        xbasis, ybasis, poisson, w, xa, Lx, ya, Ly, h, half_h, α, c_rot,
        iters, step_conv, record_step, need_final_phi)
end

function _low2d_midpoint_finish!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        Xb::Vector{T}, Yb::Vector{T}, Phi::Matrix{T}, R::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, poisson::PO, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, h::T, half_h::T, α::T, c_rot::T,
        iters::Int, step_conv::Bool, record_step::Bool,
        need_final_phi::Bool) where {T <: AbstractFloat, PO}
    _, step_g = _low2d_deposit_and_poisson!(
        Phi, R, bx_vals, by_vals, xbasis, ybasis, poisson, Xb, Yb, w;
        compute_residual = record_step)
    @inbounds for p in eachindex(X, Y, Vx, Vy, Xb, Yb)
        fx, fy = _low2d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi, Xb[p], Yb[p])
        rx = Vx[p] + half_h * fx
        ry = Vy[p] + half_h * fy
        vbx = c_rot * (rx + α * ry)
        vby = c_rot * (ry - α * rx)
        X[p] = xa + mod(X[p] + h * vbx - xa, Lx)
        Y[p] = ya + mod(Y[p] + h * vby - ya, Ly)
        Vx[p] = T(2) * vbx - Vx[p]
        Vy[p] = T(2) * vby - Vy[p]
    end
    if record_step
        ep, gp = _low2d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, xbasis, ybasis, poisson, X, Y, w;
            compute_residual = true)
        step_g = max(step_g, gp)
        ek, px, py = _low2d_kinetic_and_momentum(w, Vx, Vy)
        return ep, ek, px, py, step_g, iters, step_conv
    elseif need_final_phi
        _low2d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, xbasis, ybasis, poisson, X, Y, w;
            compute_residual = false)
    end
    return zero(T), zero(T), zero(T), zero(T), zero(T), iters, step_conv
end

function _low2d_step_midpoint!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        Xb::Vector{T}, Yb::Vector{T}, Fx::Vector{T}, Fy::Vector{T},
        Phi::Matrix{T}, R::Matrix{T}, G::Matrix{T}, Tmp::Matrix{T}, Hat::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, Mx::Matrix{T}, Kx::Matrix{T}, My::Matrix{T}, Ky::Matrix{T},
        Ux::Matrix{T}, Uy::Matrix{T}, lam_x::Vector{T}, lam_y::Vector{T},
        b1_2d::Matrix{T}, inv_lam::Matrix{T}, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, h::T, tol::T, max_iters::Int,
        B0::T) where {T <: AbstractFloat}
    poisson = _Low2DDensePoisson(
        Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, G, Tmp, Hat)
    return _low2d_step_midpoint!(
        X, Y, Vx, Vy, Xb, Yb, Fx, Fy, Phi, R,
        bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, poisson, w,
        xa, Lx, ya, Ly, h, tol, max_iters, B0, true, false)
end

function _low2d_step_energy_conserving!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Fx::Vector{T}, Fy::Vector{T},
        Phi0::Matrix{T}, Phi1::Matrix{T}, Phi_avg::Matrix{T}, R::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, breaks_x::Vector{T}, breaks_y::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, poisson::PO, w::Vector{T},
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T,
        h::T, tol::T, max_iters::Int, B0::T,
        record_step::Bool = true) where {T <: AbstractFloat, PO}
    half_h = T(0.5) * h
    half_h2 = T(0.5) * h * h
    α = -half_h * B0
    c_rot = inv(one(T) + α * α)
    @inbounds for p in eachindex(X, Y, Vx, Vy, X1, Y1, Fx, Fy)
        fx0, fy0 = _low2d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi0, X[p], Y[p])
        Fx[p] = fx0
        Fy[p] = fy0
        rx0 = Vx[p] + half_h * fx0
        ry0 = Vy[p] + half_h * fy0
        vbx0 = c_rot * (rx0 + α * ry0)
        vby0 = c_rot * (ry0 - α * rx0)
        X1[p] = X[p] + h * vbx0
        Y1[p] = Y[p] + h * vby0
    end
    iters = 0
    step_conv = false
    for k in 1:max_iters
        iters = k
        _low2d_deposit_and_poisson!(
            Phi1, R, bx_vals, by_vals, xbasis, ybasis, poisson, X1, Y1, w;
            compute_residual = false)
        @inbounds for i in eachindex(Phi0, Phi1, Phi_avg)
            Phi_avg[i] = T(0.5) * (Phi0[i] + Phi1[i])
        end
        # The change of the displacement X₁ - X is `h²/2` times the change of the path average
        # passed through the Lorentz solve, which carries no rounding of `|X|`, so the test stays
        # meaningful far from the origin.
        max_diff = zero(T)
        @inbounds for p in eachindex(X, Y, Vx, Vy, X1, Y1, Fx, Fy)
            fx, fy = _low2d_eval_grad_cellsplit!(
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis,
                breaks_x, breaks_y, gl_xi, gl_w, Phi_avg,
                X[p], Y[p], X1[p], Y1[p], xa, xb, Lx, ya, yb, Ly)
            dfx = fx - Fx[p]
            dfy = fy - Fy[p]
            d = half_h2 * c_rot * max(abs(dfx + α * dfy), abs(dfy - α * dfx))
            if d > max_diff
                max_diff = d
            end
            Fx[p] = fx
            Fy[p] = fy
            rx = Vx[p] + half_h * fx
            ry = Vy[p] + half_h * fy
            X1[p] = X[p] + h * c_rot * (rx + α * ry)
            Y1[p] = Y[p] + h * c_rot * (ry - α * rx)
        end
        if max_diff ≤ tol
            step_conv = true
            break
        end
    end
    return _low2d_energy_conserving_finish!(
        X, Y, Vx, Vy, X1, Y1, Phi0, Phi1, Phi_avg, R,
        bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis,
        breaks_x, breaks_y, gl_xi, gl_w, poisson, w,
        xa, xb, Lx, ya, yb, Ly, half_h, α, c_rot, iters, step_conv, record_step)
end

function _low2d_energy_conserving_finish!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        X1::Vector{T}, Y1::Vector{T},
        Phi0::Matrix{T}, Phi1::Matrix{T}, Phi_avg::Matrix{T}, R::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, breaks_x::Vector{T}, breaks_y::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, poisson::PO, w::Vector{T},
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T,
        half_h::T, α::T, c_rot::T, iters::Int, step_conv::Bool,
        record_step::Bool) where {T <: AbstractFloat, PO}
    ep, step_g = _low2d_deposit_and_poisson!(
        Phi1, R, bx_vals, by_vals, xbasis, ybasis, poisson, X1, Y1, w;
        compute_residual = record_step)
    @inbounds for i in eachindex(Phi0, Phi1, Phi_avg)
        Phi_avg[i] = T(0.5) * (Phi0[i] + Phi1[i])
    end
    @inbounds for p in eachindex(X, Y, Vx, Vy, X1, Y1)
        fx, fy = _low2d_eval_grad_cellsplit!(
            bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis,
            breaks_x, breaks_y, gl_xi, gl_w, Phi_avg,
            X[p], Y[p], X1[p], Y1[p], xa, xb, Lx, ya, yb, Ly)
        rx = Vx[p] + half_h * fx
        ry = Vy[p] + half_h * fy
        vbx = c_rot * (rx + α * ry)
        vby = c_rot * (ry - α * rx)
        X[p] = xa + mod(X1[p] - xa, Lx)
        Y[p] = ya + mod(Y1[p] - ya, Ly)
        Vx[p] = T(2) * vbx - Vx[p]
        Vy[p] = T(2) * vby - Vy[p]
    end
    copyto!(Phi0, Phi1)
    if record_step
        ek, px, py = _low2d_kinetic_and_momentum(w, Vx, Vy)
        return ep, ek, px, py, step_g, iters, step_conv
    end
    return zero(T), zero(T), zero(T), zero(T), zero(T), iters, step_conv
end

function _low2d_step_energy_conserving!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Fx::Vector{T}, Fy::Vector{T},
        Phi0::Matrix{T}, Phi1::Matrix{T}, Phi_avg::Matrix{T},
        R::Matrix{T}, G::Matrix{T}, Tmp::Matrix{T}, Hat::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, breaks_x::Vector{T}, breaks_y::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T},
        Mx::Matrix{T}, Kx::Matrix{T}, My::Matrix{T}, Ky::Matrix{T},
        Ux::Matrix{T}, Uy::Matrix{T}, lam_x::Vector{T}, lam_y::Vector{T},
        b1_2d::Matrix{T}, inv_lam::Matrix{T}, w::Vector{T},
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T,
        h::T, tol::T, max_iters::Int,
        B0::T) where {T <: AbstractFloat}
    poisson = _Low2DDensePoisson(
        Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, G, Tmp, Hat)
    return _low2d_step_energy_conserving!(
        X, Y, Vx, Vy, X1, Y1, Fx, Fy, Phi0, Phi1, Phi_avg, R,
        bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis,
        breaks_x, breaks_y, gl_xi, gl_w, poisson, w,
        xa, xb, Lx, ya, yb, Ly, h, tol, max_iters, B0, true)
end

function _low2d_step_gauss4!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, X2::Vector{T}, Y2::Vector{T},
        Fx1::Vector{T}, Fy1::Vector{T}, Fx2::Vector{T}, Fy2::Vector{T},
        Phi::Matrix{T}, Phi1::Matrix{T}, Phi2::Matrix{T}, R::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, poisson::PO, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, h::T, tol::T, max_iters::Int, B0::T,
        record_step::Bool = true,
        need_final_phi::Bool = false) where {T <: AbstractFloat, PO}
    s3 = sqrt(T(3))
    a11 = T(0.25)
    a12 = T(0.25) - s3 / T(6)
    a21 = T(0.25) + s3 / T(6)
    a22 = a11
    half_h = T(0.5) * h
    # Complex Lorentz form: v = vx + i vy, v̇ = f - i ω v with ω = -B0 (q = -1).
    # Stage velocities satisfy (I + i h ω A) [V1; V2] = [r1; r2]; precompute 2×2 inverse once.
    ω = -B0
    i_hω = Complex{T}(zero(T), h * ω)
    c11 = one(Complex{T}) + i_hω * a11
    c12 = i_hω * a12
    c21 = i_hω * a21
    c22 = one(Complex{T}) + i_hω * a22
    inv_det = inv(c11 * c22 - c12 * c21)
    m11 = c22 * inv_det
    m12 = -c12 * inv_det
    m21 = -c21 * inv_det
    m22 = c11 * inv_det
    ha11 = h * a11
    ha12 = h * a12
    ha21 = h * a21
    ha22 = h * a22

    @inbounds for p in eachindex(X, Y, Vx, Vy, X1, Y1, X2, Y2, Fx1, Fy1, Fx2, Fy2)
        v0 = Complex{T}(Vx[p], Vy[p])
        V1 = (m11 + m12) * v0
        V2 = (m21 + m22) * v0
        X1[p] = X[p] + ha11 * real(V1) + ha12 * real(V2)
        Y1[p] = Y[p] + ha11 * imag(V1) + ha12 * imag(V2)
        X2[p] = X[p] + ha21 * real(V1) + ha22 * real(V2)
        Y2[p] = Y[p] + ha21 * imag(V1) + ha22 * imag(V2)
        Fx1[p] = zero(T)
        Fy1[p] = zero(T)
        Fx2[p] = zero(T)
        Fy2[p] = zero(T)
    end
    iters = 0
    step_conv = false
    for k in 1:max_iters
        iters = k
        _low2d_deposit_and_poisson!(
            Phi1, R, bx_vals, by_vals, xbasis, ybasis, poisson, X1, Y1, w;
            compute_residual = false)
        _low2d_deposit_and_poisson!(
            Phi2, R, bx_vals, by_vals, xbasis, ybasis, poisson, X2, Y2, w;
            compute_residual = false)
        # The change of each stage displacement Xᵢ - X is `h A` times the change of the stage
        # velocities, which the Lorentz solve takes from the change of `h A F` alone; it carries no
        # rounding of `|X|`, so the test stays meaningful far from the origin.
        max_diff = zero(T)
        @inbounds for p in eachindex(X, Y, Vx, Vy, X1, Y1, X2, Y2, Fx1, Fy1, Fx2, Fy2)
            fx1, fy1 = _low2d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi1, X1[p], Y1[p])
            fx2, fy2 = _low2d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi2, X2[p], Y2[p])
            f1 = Complex{T}(fx1, fy1)
            f2 = Complex{T}(fx2, fy2)
            df1 = f1 - Complex{T}(Fx1[p], Fy1[p])
            df2 = f2 - Complex{T}(Fx2[p], Fy2[p])
            dr1 = ha11 * df1 + ha12 * df2
            dr2 = ha21 * df1 + ha22 * df2
            dV1 = m11 * dr1 + m12 * dr2
            dV2 = m21 * dr1 + m22 * dr2
            dX1 = ha11 * dV1 + ha12 * dV2
            dX2 = ha21 * dV1 + ha22 * dV2
            d = max(abs(real(dX1)), abs(imag(dX1)), abs(real(dX2)), abs(imag(dX2)))
            if d > max_diff
                max_diff = d
            end
            Fx1[p] = fx1
            Fy1[p] = fy1
            Fx2[p] = fx2
            Fy2[p] = fy2
            v0 = Complex{T}(Vx[p], Vy[p])
            r1 = v0 + ha11 * f1 + ha12 * f2
            r2 = v0 + ha21 * f1 + ha22 * f2
            V1 = m11 * r1 + m12 * r2
            V2 = m21 * r1 + m22 * r2
            X1[p] = X[p] + ha11 * real(V1) + ha12 * real(V2)
            Y1[p] = Y[p] + ha11 * imag(V1) + ha12 * imag(V2)
            X2[p] = X[p] + ha21 * real(V1) + ha22 * real(V2)
            Y2[p] = Y[p] + ha21 * imag(V1) + ha22 * imag(V2)
        end
        if max_diff ≤ tol
            step_conv = true
            break
        end
    end
    return _low2d_gauss4_finish!(
        X, Y, Vx, Vy, X1, Y1, X2, Y2, Phi, Phi1, Phi2, R,
        bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, poisson, w,
        xa, Lx, ya, Ly, half_h, ω, ha11, ha12, ha21, ha22, m11, m12, m21, m22,
        iters, step_conv, record_step, need_final_phi)
end

function _low2d_gauss4_finish!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, X2::Vector{T}, Y2::Vector{T},
        Phi::Matrix{T}, Phi1::Matrix{T}, Phi2::Matrix{T}, R::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, poisson::PO, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, half_h::T, ω::T,
        ha11::T, ha12::T, ha21::T, ha22::T,
        m11::Complex{T}, m12::Complex{T}, m21::Complex{T}, m22::Complex{T},
        iters::Int, step_conv::Bool, record_step::Bool,
        need_final_phi::Bool) where {T <: AbstractFloat, PO}
    _, g1 = _low2d_deposit_and_poisson!(
        Phi1, R, bx_vals, by_vals, xbasis, ybasis, poisson, X1, Y1, w;
        compute_residual = record_step)
    _, g2 = _low2d_deposit_and_poisson!(
        Phi2, R, bx_vals, by_vals, xbasis, ybasis, poisson, X2, Y2, w;
        compute_residual = record_step)
    step_g = max(g1, g2)
    @inbounds for p in eachindex(X, Y, Vx, Vy, X1, Y1, X2, Y2)
        fx1, fy1 = _low2d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi1, X1[p], Y1[p])
        fx2, fy2 = _low2d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi2, X2[p], Y2[p])
        f1 = Complex{T}(fx1, fy1)
        f2 = Complex{T}(fx2, fy2)
        v0 = Complex{T}(Vx[p], Vy[p])
        r1 = v0 + ha11 * f1 + ha12 * f2
        r2 = v0 + ha21 * f1 + ha22 * f2
        V1 = m11 * r1 + m12 * r2
        V2 = m21 * r1 + m22 * r2
        Vsum = V1 + V2
        X[p] = xa + mod(X[p] + half_h * real(Vsum) - xa, Lx)
        Y[p] = ya + mod(Y[p] + half_h * imag(Vsum) - ya, Ly)
        v_new = v0 + half_h * ((f1 + f2) - Complex{T}(zero(T), ω) * Vsum)
        Vx[p] = real(v_new)
        Vy[p] = imag(v_new)
    end
    if record_step
        ep, gp = _low2d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, xbasis, ybasis, poisson, X, Y, w;
            compute_residual = true)
        step_g = max(step_g, gp)
        ek, px, py = _low2d_kinetic_and_momentum(w, Vx, Vy)
        return ep, ek, px, py, step_g, iters, step_conv
    elseif need_final_phi
        _low2d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, xbasis, ybasis, poisson, X, Y, w;
            compute_residual = false)
    end
    return zero(T), zero(T), zero(T), zero(T), zero(T), iters, step_conv
end

function _low2d_step_gauss4!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, X2::Vector{T}, Y2::Vector{T},
        Fx1::Vector{T}, Fy1::Vector{T}, Fx2::Vector{T}, Fy2::Vector{T},
        Phi::Matrix{T}, Phi1::Matrix{T}, Phi2::Matrix{T},
        R::Matrix{T}, G::Matrix{T}, Tmp::Matrix{T}, Hat::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, Mx::Matrix{T}, Kx::Matrix{T}, My::Matrix{T}, Ky::Matrix{T},
        Ux::Matrix{T}, Uy::Matrix{T}, lam_x::Vector{T}, lam_y::Vector{T},
        b1_2d::Matrix{T}, inv_lam::Matrix{T}, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, h::T, tol::T, max_iters::Int,
        B0::T) where {T <: AbstractFloat}
    poisson = _Low2DDensePoisson(
        Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, G, Tmp, Hat)
    return _low2d_step_gauss4!(
        X, Y, Vx, Vy, X1, Y1, X2, Y2, Fx1, Fy1, Fx2, Fy2, Phi, Phi1, Phi2, R,
        bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, poisson, w,
        xa, Lx, ya, Ly, h, tol, max_iters, B0, true, false)
end

function _make_low2d_midpoint_residual!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        Xb::Vector{T}, Yb::Vector{T}, Phi::Matrix{T}, R::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, poisson::PO, w::Vector{T},
        half_h::T, α::T, c_rot::T) where {T <: AbstractFloat, PO}
    np = length(X)
    return function (res::Vector{T}, δ::Vector{T}, ::Any)
        @inbounds for p in 1:np
            Xb[p] = X[p] + δ[p]
            Yb[p] = Y[p] + δ[np + p]
        end
        _low2d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, xbasis, ybasis, poisson, Xb, Yb, w;
            compute_residual = false)
        @inbounds for p in 1:np
            fx, fy = _low2d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi, Xb[p], Yb[p])
            rx = Vx[p] + half_h * fx
            ry = Vy[p] + half_h * fy
            res[p] = δ[p] - half_h * c_rot * (rx + α * ry)
            res[np + p] = δ[np + p] - half_h * c_rot * (ry - α * rx)
        end
        return res
    end
end

function _make_low2d_ec_residual!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        X1::Vector{T}, Y1::Vector{T},
        Phi0::Matrix{T}, Phi1::Matrix{T}, Phi_avg::Matrix{T}, R::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, breaks_x::Vector{T}, breaks_y::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, poisson::PO, w::Vector{T},
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T,
        h::T, half_h::T, α::T, c_rot::T) where {T <: AbstractFloat, PO}
    np = length(X)
    return function (res::Vector{T}, δ::Vector{T}, ::Any)
        @inbounds for p in 1:np
            X1[p] = X[p] + δ[p]
            Y1[p] = Y[p] + δ[np + p]
        end
        _low2d_deposit_and_poisson!(
            Phi1, R, bx_vals, by_vals, xbasis, ybasis, poisson, X1, Y1, w;
            compute_residual = false)
        @inbounds for i in eachindex(Phi0, Phi1, Phi_avg)
            Phi_avg[i] = T(0.5) * (Phi0[i] + Phi1[i])
        end
        @inbounds for p in 1:np
            fx, fy = _low2d_eval_grad_cellsplit!(
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis,
                breaks_x, breaks_y, gl_xi, gl_w, Phi_avg,
                X[p], Y[p], X1[p], Y1[p], xa, xb, Lx, ya, yb, Ly)
            rx = Vx[p] + half_h * fx
            ry = Vy[p] + half_h * fy
            res[p] = δ[p] - h * c_rot * (rx + α * ry)
            res[np + p] = δ[np + p] - h * c_rot * (ry - α * rx)
        end
        return res
    end
end

function _make_low2d_gauss4_residual!(
        X::Vector{T}, Y::Vector{T}, Vx::Vector{T}, Vy::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, X2::Vector{T}, Y2::Vector{T},
        Phi1::Matrix{T}, Phi2::Matrix{T}, R::Matrix{T},
        bx_vals::Vector{T}, dbx_vals::Vector{T}, by_vals::Vector{T}, dby_vals::Vector{T},
        xbasis, ybasis, poisson::PO, w::Vector{T},
        ha11::T, ha12::T, ha21::T, ha22::T,
        m11::Complex{T}, m12::Complex{T}, m21::Complex{T},
        m22::Complex{T}) where {T <: AbstractFloat, PO}
    np = length(X)
    return function (res::Vector{T}, δ::Vector{T}, ::Any)
        @inbounds for p in 1:np
            X1[p] = X[p] + δ[p]
            Y1[p] = Y[p] + δ[np + p]
            X2[p] = X[p] + δ[2 * np + p]
            Y2[p] = Y[p] + δ[3 * np + p]
        end
        _low2d_deposit_and_poisson!(
            Phi1, R, bx_vals, by_vals, xbasis, ybasis, poisson, X1, Y1, w;
            compute_residual = false)
        _low2d_deposit_and_poisson!(
            Phi2, R, bx_vals, by_vals, xbasis, ybasis, poisson, X2, Y2, w;
            compute_residual = false)
        @inbounds for p in 1:np
            fx1, fy1 = _low2d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi1, X1[p], Y1[p])
            fx2, fy2 = _low2d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi2, X2[p], Y2[p])
            f1 = Complex{T}(fx1, fy1)
            f2 = Complex{T}(fx2, fy2)
            v0 = Complex{T}(Vx[p], Vy[p])
            r1 = v0 + ha11 * f1 + ha12 * f2
            r2 = v0 + ha21 * f1 + ha22 * f2
            V1 = m11 * r1 + m12 * r2
            V2 = m21 * r1 + m22 * r2
            res[p] = δ[p] - (ha11 * real(V1) + ha12 * real(V2))
            res[np + p] = δ[np + p] - (ha11 * imag(V1) + ha12 * imag(V2))
            res[2 * np + p] = δ[2 * np + p] - (ha21 * real(V1) + ha22 * real(V2))
            res[3 * np + p] = δ[3 * np + p] - (ha21 * imag(V1) + ha22 * imag(V2))
        end
        return res
    end
end

function _periodic_1d_poisson_eigen(xq::SplineQuadrature{T}) where {T <: AbstractFloat}
    Φ0 = Matrix{T}(basis_values(xq, 0))
    Φ1 = Matrix{T}(basis_values(xq, 1))
    w = quadrature_weights(xq)
    M = Matrix{T}(Symmetric(Φ0 * Diagonal(w) * Φ0'))
    K = Matrix{T}(Symmetric(Φ1 * Diagonal(w) * Φ1'))
    b1 = Vector{T}(basis_integrals(xq))
    ev = eigen(Symmetric(K), Symmetric(M))
    lam = max.(Vector{T}(ev.values), zero(T))
    U = Matrix{T}(ev.vectors)
    return M, K, b1, lam, U
end

"""
    integrate(problem::LowVlasov2DProblem,
              method::SpaceTimeGalerkin{<:LowFlowMap2DAnsatz, <:LowVariationalCoupling};
              on_failure = :warn)

Integrate a 2D2V (`t + x + y + vₓ + v_y`) [`LowVlasov2DProblem`](@ref) with a
[`LowFlowMap2DAnsatz`](@ref) and [`LowVariationalCoupling`](@ref) using the exact 2D periodic
Poisson solver (`SimpleSplines.SpectralOperator` on uniform `Float32`/`Float64` meshes, Kronecker
eigenbasis otherwise) and the selected variational time scheme (`:midpoint`, `:energy_conserving`,
or `:gauss4`).

Returns a named tuple `(; times, electric_energy, kinetic_energy, total_energy, momentum_x,
momentum_y, gauss_residual, positions_x, positions_y, velocities_x, velocities_y, weights,
phi_coeffs, max_iterations, converged)`:

- `times`: timestamps of the recorded steps (controlled by `diagnostics_every`; empty when `0`).
- `electric_energy`: electrostatic field energy `½ ∫ |∇ϕ|² dx dy` at each recorded step.
- `kinetic_energy`: characteristic kinetic energy `½ ∑ w_p (Vx_p² + Vy_p²)` at each recorded step.
- `total_energy`: `kinetic_energy .+ electric_energy` at each recorded step.
- `momentum_x`, `momentum_y`: total characteristic momenta `∑ w_p Vx_p` and `∑ w_p Vy_p` at each
  recorded step.
- `gauss_residual`: maximum discrete Gauss law residual `‖K_x Φ M_y + M_x Φ K_y - (b_1 - ρ)‖_∞`
  at each recorded step. The `Φ` of each step is the solution of this linear system, so the
  residual measures the field solve and not the evolution.
- `positions_x`, `positions_y`, `velocities_x`, `velocities_y`, `weights`: final characteristic
  positions (wrapped into `xspan`), velocities, and non-negative normalised Liouville weights.
- `phi_coeffs`: final tensor B-spline coefficient matrix `Φ` of the zero-mean doubly periodic
  base potential `ϕ`.
- `max_iterations`: maximum fixed-point iteration count reached across all steps.
- `converged`: `true` if every step satisfied the fixed-point tolerance within `max_iterations`.

A step that does not converge warns with `on_failure = :warn`, the default, and the run goes on;
with `on_failure = :error` it throws an `ErrorException`. Both name the step and its iteration
count. Any other value of `on_failure` throws an `ArgumentError` before the first step.
"""
function integrate(problem::LowVlasov2DProblem,
        method::SpaceTimeGalerkin{<:LowFlowMap2DAnsatz, <:LowVariationalCoupling};
        on_failure = :warn)
    a = ansatz(method)
    _check_low_2d_compatibility(problem, a)
    return _integrate_low_2d(problem, a, coupling(method); on_failure)
end

function _integrate_low_2d(problem::LowVlasov2DProblem{T}, a::LowFlowMap2DAnsatz{T},
        c::LowVariationalCoupling{TT, M};
        on_failure = :warn) where {T <: AbstractFloat, TT, M}
    check_on_failure(on_failure)
    t0, t1 = timespan(problem)
    h = timestep(problem)
    nsteps = ntimesteps(t0, t1, h)
    nsteps ≥ 1 || throw(ArgumentError(
        "timespan ($t0, $t1) and timestep $h yield fewer than 1 step ($nsteps)"))

    tol = c.tol === nothing ? T(100) * eps(T) : convert(T, c.tol)
    max_iters = c.max_iterations
    scheme = c.scheme
    diag_ev = c.diagnostics_every

    poisson = _build_low2d_poisson(a)
    return _integrate_low_2d_run!(
        problem, a, poisson, t0, h, nsteps, tol, max_iters, scheme, diag_ev, Val(M),
        on_failure)
end

@inline function _low2d_record_diag!(
        times::Vector{T}, electric_energy::Vector{T}, kinetic_energy::Vector{T},
        total_energy::Vector{T}, momentum_x::Vector{T}, momentum_y::Vector{T},
        gauss_residual::Vector{T}, rec_idx::Int, t::T, ep::T, ek::T,
        px::T, py::T, step_g::T) where {T <: AbstractFloat}
    idx = rec_idx + 1
    @inbounds begin
        times[idx] = t
        electric_energy[idx] = ep
        kinetic_energy[idx] = ek
        total_energy[idx] = ek + ep
        momentum_x[idx] = px
        momentum_y[idx] = py
        gauss_residual[idx] = step_g
    end
    return idx
end

function _integrate_low_2d_run!(problem::LowVlasov2DProblem{T}, a::LowFlowMap2DAnsatz{T},
        poisson::PO, t0::T, h::T, nsteps::Int, tol::T, max_iters::Int,
        scheme::Symbol, diag_ev::Int, ::Val{M},
        on_failure::Symbol) where {T <: AbstractFloat, PO, M}
    xbasis = a.xbasis
    ybasis = a.ybasis
    nx = nbasis(xbasis)
    ny = nbasis(ybasis)
    (xa, xb), (ya, yb) = xspan(problem)
    Lx = xb - xa
    Ly = yb - ya
    X, Y, Vx, Vy, w = _seed_low_2d_particles(problem, a)
    B0 = problem.B0

    nrec = diag_ev == 0 ? 0 : 1 + (nsteps ÷ diag_ev) + (nsteps % diag_ev == 0 ? 0 : 1)
    times = Vector{T}(undef, nrec)
    electric_energy = Vector{T}(undef, nrec)
    kinetic_energy = Vector{T}(undef, nrec)
    total_energy = Vector{T}(undef, nrec)
    momentum_x = Vector{T}(undef, nrec)
    momentum_y = Vector{T}(undef, nrec)
    gauss_residual = Vector{T}(undef, nrec)

    Phi = zeros(T, nx, ny)
    R = zeros(T, nx, ny)
    bx_vals = zeros(T, degree(xbasis) + 1)
    dbx_vals = zeros(T, degree(xbasis) + 1)
    by_vals = zeros(T, degree(ybasis) + 1)
    dby_vals = zeros(T, degree(ybasis) + 1)

    rec_idx = 0
    if diag_ev > 0
        rec_idx = 1
        times[1] = t0
        ep0, g0 = _low2d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, xbasis, ybasis, poisson, X, Y, w;
            compute_residual = true)
        ek0, px0, py0 = _low2d_kinetic_and_momentum(w, Vx, Vy)
        electric_energy[1] = ep0
        kinetic_energy[1] = ek0
        total_energy[1] = ek0 + ep0
        momentum_x[1] = px0
        momentum_y[1] = py0
        gauss_residual[1] = g0
    elseif scheme === :energy_conserving
        _low2d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, xbasis, ybasis, poisson, X, Y, w;
            compute_residual = false)
    end

    max_it_used = 0
    all_converged = true

    if scheme === :midpoint
        Xb = similar(X)
        Yb = similar(Y)
        Fx = similar(X)
        Fy = similar(Y)
        if M == 0
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                ep, ek, px, py, step_g, iters, step_conv = _low2d_step_midpoint!(
                    X, Y, Vx, Vy, Xb, Yb, Fx, Fy, Phi, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, poisson, w,
                    xa, Lx, ya, Ly, h, tol, max_iters, B0, record_step, need_final_phi)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low2d_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum_x, momentum_y, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, px, py, step_g)
                end
            end
        else
            half_h = T(0.5) * h
            α = -half_h * B0
            c_rot = inv(one(T) + α * α)
            np = length(X)
            δ = Vector{T}(undef, 2 * np)
            F! = _make_low2d_midpoint_residual!(
                X, Y, Vx, Vy, Xb, Yb, Phi, R, bx_vals, dbx_vals, by_vals, dby_vals,
                xbasis, ybasis, poisson, w, half_h, α, c_rot)
            nlprob = GeometricSolvers.NonlinearProblem(F!, _low_anderson_noop_jacobian!)
            opts = _low_anderson_options(T, tol, max_iters)
            solver = GeometricSolvers.init(
                nlprob, δ, GeometricSolvers.Anderson(Val(M)); options = opts)
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                for p in 1:np
                    vbx0 = c_rot * (Vx[p] + α * Vy[p])
                    vby0 = c_rot * (Vy[p] - α * Vx[p])
                    δ[p] = half_h * vbx0
                    δ[np + p] = half_h * vby0
                end
                δ_sol, st = GeometricSolvers.solve!(solver, δ)
                iters = Int(st.iterations)
                step_conv = st.code == GeometricSolvers.SUCCESS
                for p in 1:np
                    Xb[p] = X[p] + δ_sol[p]
                    Yb[p] = Y[p] + δ_sol[np + p]
                end
                ep, ek, px, py, step_g, iters, step_conv = _low2d_midpoint_finish!(
                    X, Y, Vx, Vy, Xb, Yb, Phi, R, bx_vals, dbx_vals, by_vals, dby_vals,
                    xbasis, ybasis, poisson, w, xa, Lx, ya, Ly, h, half_h, α, c_rot,
                    iters, step_conv, record_step, need_final_phi)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low2d_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum_x, momentum_y, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, px, py, step_g)
                end
            end
        end
    elseif scheme === :energy_conserving
        X1 = similar(X)
        Y1 = similar(Y)
        Fx = similar(X)
        Fy = similar(Y)
        Phi1 = zeros(T, nx, ny)
        Phi_avg = zeros(T, nx, ny)
        breaks_x = Vector{T}(breakpoints(mesh(xbasis)))
        breaks_y = Vector{T}(breakpoints(mesh(ybasis)))
        nq_seg = fld(degree(xbasis) + degree(ybasis), 2) + 1
        ref_quad = SplineQuadrature(
            BSplineBasis(UniformMesh(1, -one(T) .. one(T)), 1, Free()); nq = nq_seg)
        gl_xi = Vector{T}(quadrature_nodes(ref_quad))
        gl_w = Vector{T}(quadrature_weights(ref_quad))
        if M == 0
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                ep, ek, px, py, step_g, iters, step_conv = _low2d_step_energy_conserving!(
                    X, Y, Vx, Vy, X1, Y1, Fx, Fy, Phi, Phi1, Phi_avg, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis,
                    breaks_x, breaks_y, gl_xi, gl_w, poisson, w,
                    xa, xb, Lx, ya, yb, Ly, h, tol, max_iters, B0, record_step)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low2d_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum_x, momentum_y, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, px, py, step_g)
                end
            end
        else
            half_h = T(0.5) * h
            α = -half_h * B0
            c_rot = inv(one(T) + α * α)
            np = length(X)
            δ = Vector{T}(undef, 2 * np)
            F! = _make_low2d_ec_residual!(
                X, Y, Vx, Vy, X1, Y1, Phi, Phi1, Phi_avg, R,
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis,
                breaks_x, breaks_y, gl_xi, gl_w, poisson, w,
                xa, xb, Lx, ya, yb, Ly, h, half_h, α, c_rot)
            nlprob = GeometricSolvers.NonlinearProblem(F!, _low_anderson_noop_jacobian!)
            opts = _low_anderson_options(T, tol, max_iters)
            solver = GeometricSolvers.init(
                nlprob, δ, GeometricSolvers.Anderson(Val(M)); options = opts)
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                for p in 1:np
                    fx0, fy0 = _low2d_eval_grad_point!(
                        bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, Phi, X[p],
                        Y[p])
                    rx0 = Vx[p] + half_h * fx0
                    ry0 = Vy[p] + half_h * fy0
                    δ[p] = h * c_rot * (rx0 + α * ry0)
                    δ[np + p] = h * c_rot * (ry0 - α * rx0)
                end
                δ_sol, st = GeometricSolvers.solve!(solver, δ)
                iters = Int(st.iterations)
                step_conv = st.code == GeometricSolvers.SUCCESS
                for p in 1:np
                    X1[p] = X[p] + δ_sol[p]
                    Y1[p] = Y[p] + δ_sol[np + p]
                end
                ep, ek, px, py, step_g, iters, step_conv = _low2d_energy_conserving_finish!(
                    X, Y, Vx, Vy, X1, Y1, Phi, Phi1, Phi_avg, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis,
                    breaks_x, breaks_y, gl_xi, gl_w, poisson, w,
                    xa, xb, Lx, ya, yb, Ly, half_h, α, c_rot,
                    iters, step_conv, record_step)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low2d_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum_x, momentum_y, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, px, py, step_g)
                end
            end
        end
    else
        X1 = similar(X)
        Y1 = similar(Y)
        X2 = similar(X)
        Y2 = similar(Y)
        Fx1 = similar(X)
        Fy1 = similar(Y)
        Fx2 = similar(X)
        Fy2 = similar(Y)
        Phi1 = zeros(T, nx, ny)
        Phi2 = zeros(T, nx, ny)
        if M == 0
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                ep, ek, px, py, step_g, iters, step_conv = _low2d_step_gauss4!(
                    X, Y, Vx, Vy, X1, Y1, X2, Y2, Fx1, Fy1, Fx2, Fy2,
                    Phi, Phi1, Phi2, R, bx_vals, dbx_vals, by_vals, dby_vals,
                    xbasis, ybasis, poisson, w, xa, Lx, ya, Ly, h, tol, max_iters, B0,
                    record_step, need_final_phi)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low2d_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum_x, momentum_y, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, px, py, step_g)
                end
            end
        else
            s3 = sqrt(T(3))
            a11 = T(0.25)
            a12 = T(0.25) - s3 / T(6)
            a21 = T(0.25) + s3 / T(6)
            a22 = a11
            half_h = T(0.5) * h
            ω = -B0
            i_hω = Complex{T}(zero(T), h * ω)
            c11 = one(Complex{T}) + i_hω * a11
            c12 = i_hω * a12
            c21 = i_hω * a21
            c22 = one(Complex{T}) + i_hω * a22
            inv_det = inv(c11 * c22 - c12 * c21)
            m11 = c22 * inv_det
            m12 = -c12 * inv_det
            m21 = -c21 * inv_det
            m22 = c11 * inv_det
            ha11 = h * a11
            ha12 = h * a12
            ha21 = h * a21
            ha22 = h * a22
            np = length(X)
            δ = Vector{T}(undef, 4 * np)
            F! = _make_low2d_gauss4_residual!(
                X, Y, Vx, Vy, X1, Y1, X2, Y2, Phi1, Phi2, R,
                bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, poisson, w,
                ha11, ha12, ha21, ha22, m11, m12, m21, m22)
            nlprob = GeometricSolvers.NonlinearProblem(F!, _low_anderson_noop_jacobian!)
            opts = _low_anderson_options(T, tol, max_iters)
            solver = GeometricSolvers.init(
                nlprob, δ, GeometricSolvers.Anderson(Val(M)); options = opts)
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                for p in 1:np
                    v0 = Complex{T}(Vx[p], Vy[p])
                    V1 = (m11 + m12) * v0
                    V2 = (m21 + m22) * v0
                    δ[p] = ha11 * real(V1) + ha12 * real(V2)
                    δ[np + p] = ha11 * imag(V1) + ha12 * imag(V2)
                    δ[2 * np + p] = ha21 * real(V1) + ha22 * real(V2)
                    δ[3 * np + p] = ha21 * imag(V1) + ha22 * imag(V2)
                end
                δ_sol, st = GeometricSolvers.solve!(solver, δ)
                iters = Int(st.iterations)
                step_conv = st.code == GeometricSolvers.SUCCESS
                for p in 1:np
                    X1[p] = X[p] + δ_sol[p]
                    Y1[p] = Y[p] + δ_sol[np + p]
                    X2[p] = X[p] + δ_sol[2 * np + p]
                    Y2[p] = Y[p] + δ_sol[3 * np + p]
                end
                ep, ek, px, py, step_g, iters, step_conv = _low2d_gauss4_finish!(
                    X, Y, Vx, Vy, X1, Y1, X2, Y2, Phi, Phi1, Phi2, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, xbasis, ybasis, poisson, w,
                    xa, Lx, ya, Ly, half_h, ω, ha11, ha12, ha21, ha22, m11, m12, m21, m22,
                    iters, step_conv, record_step, need_final_phi)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low2d_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum_x, momentum_y, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, px, py, step_g)
                end
            end
        end
    end

    return (;
        times,
        electric_energy,
        kinetic_energy,
        total_energy,
        momentum_x,
        momentum_y,
        gauss_residual,
        positions_x = X,
        positions_y = Y,
        velocities_x = Vx,
        velocities_y = Vy,
        weights = w,
        phi_coeffs = Phi,
        max_iterations = max_it_used,
        converged = all_converged)
end
