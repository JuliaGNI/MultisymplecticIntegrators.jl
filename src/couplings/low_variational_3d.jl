function SpaceTimeGalerkin(ansatz::LowFlowMap3DAnsatz,
        coupling::LowVariationalCoupling = LowVariationalCoupling();
        initial_guess::SlabInitialGuess = Continuation(),
        linear_solver::Bool = false)
    return SpaceTimeGalerkin{typeof(ansatz), typeof(coupling), typeof(initial_guess)}(
        ansatz, coupling, initial_guess, linear_solver)
end

function integrate(::LowVlasov3DProblem, ansatz::LowFlowMap3DAnsatz; kwargs...)
    throw(ArgumentError("$(nameof(typeof(ansatz))) is an ansatz, not a method; " *
                        "integrate with SpaceTimeGalerkin(ansatz)"))
end

function integrate(::LowVlasov3DProblem,
        method::SpaceTimeGalerkin{<:LowFlowMap3DAnsatz, <:SlabCoupling})
    throw(ArgumentError("$(nameof(typeof(coupling(method)))) cannot pair with a " *
                        "LowFlowMap3DAnsatz; use LowVariationalCoupling()"))
end

function _check_low_3d_compatibility(problem::LowVlasov3DProblem{TP},
        ansatz::LowFlowMap3DAnsatz{TA}) where {TP, TA}
    TP === TA || throw(ArgumentError(
        "problem element type $TP does not match ansatz element type $TA"))
    xspan(problem) == xspan(ansatz) || throw(ArgumentError(
        "problem xspan $(xspan(problem)) does not match ansatz xspan $(xspan(ansatz))"))
    vspan(problem) == vspan(ansatz) || throw(ArgumentError(
        "problem vspan $(vspan(problem)) does not match ansatz vspan $(vspan(ansatz))"))
    return nothing
end

# The product of positive factors as a significand in [1/2, 1) and a binary exponent. A raw
# Liouville weight, `f₀` times three velocity Jacobian factors, can leave the range of `T` (a
# strong velocity stretch, a large density) while its normalised value does not.
@inline function _low3d_scaled_prod(factors::Tuple{T, Vararg{T}}) where {T <: AbstractFloat}
    m = one(T)
    e = 0
    for x in factors
        mx, ex = frexp(x)
        m, em = frexp(m * mx)
        e += ex + em
    end
    return m, e
end

# Scale the weights `w[i] * 2^e[i]` to sum to `vol`.
function _low3d_normalise_weights!(
        w::Vector{T}, e::Vector{Int}, vol::T) where {T <: AbstractFloat}
    emax = maximum(i -> w[i] > zero(T) ? e[i] : typemin(Int), eachindex(w, e))
    emax == typemin(Int) && throw(ArgumentError(
        "initial_distribution integrates to zero on xspan × vspan"))
    s = sum(i -> ldexp(w[i], e[i] - emax), eachindex(w, e))
    mv, ev = frexp(vol)
    c = mv / s
    @inbounds for i in eachindex(w, e)
        w[i] = ldexp(w[i] * c, e[i] - emax + ev)
    end
    return w
end

# Initialise 6D phase-space characteristics and normalised non-negative Liouville weights. The
# normalisation fixes the total weight to `Lx Ly Lz`, so a raw weight keeps only the factors that
# vary between markers: `f₀` and the velocity Jacobian.
function _seed_low_3d_particles(problem::LowVlasov3DProblem{T},
        a::LowFlowMap3DAnsatz{T}) where {T <: AbstractFloat}
    (xa, xb), (ya, yb), (za, zb) = xspan(problem)
    (vxa, vxb), (vya, vyb), (vza, vzb) = vspan(problem)
    Lx = xb - xa
    Ly = yb - ya
    Lz = zb - za
    Lvx = vxb - vxa
    Lvy = vyb - vya
    Lvz = vzb - vza
    vx_mid = T(0.5) * (vxa + vxb)
    vy_mid = T(0.5) * (vya + vyb)
    vz_mid = T(0.5) * (vza + vzb)
    vx_half = T(0.5) * Lvx
    vy_half = T(0.5) * Lvy
    vz_half = T(0.5) * Lvz
    beta = a.velocity_stretch
    sinh_beta = iszero(beta) ? one(T) : sinh(beta)
    p = parameters(problem)
    vol_x = Lx * Ly * Lz

    np = prod(a.nparticles)
    X = Vector{T}(undef, np)
    Y = Vector{T}(undef, np)
    Z = Vector{T}(undef, np)
    Vx = Vector{T}(undef, np)
    Vy = Vector{T}(undef, np)
    Vz = Vector{T}(undef, np)
    w = Vector{T}(undef, np)
    ew = Vector{Int}(undef, np)

    if a.seeding === :hybrid
        nxp, nyp, nzp, nv = a.nparticles[1], a.nparticles[2], a.nparticles[3],
        a.nparticles[4]
        nhalf = nv ÷ 2
        dx0 = Lx / convert(T, nxp)
        dy0 = Ly / convert(T, nyp)
        dz0 = Lz / convert(T, nzp)
        vx_tab = Vector{T}(undef, nv)
        vy_tab = Vector{T}(undef, nv)
        vz_tab = Vector{T}(undef, nv)
        dv_tab = Vector{T}(undef, nv)
        dv_exp = Vector{Int}(undef, nv)
        @inbounds for iv in 1:nhalf
            u1 = _radical_inverse(iv, 2, T)
            u2 = _radical_inverse(iv, 3, T)
            u3 = _radical_inverse(iv, 5, T)
            vx1, dvx = _map_velocity(u1, vxa, Lvx, vx_mid, vx_half, beta, sinh_beta)
            vy1, dvy = _map_velocity(u2, vya, Lvy, vy_mid, vy_half, beta, sinh_beta)
            vz1, dvz = _map_velocity(u3, vza, Lvz, vz_mid, vz_half, beta, sinh_beta)
            j = 2 * iv - 1
            vx_tab[j] = vx1
            vy_tab[j] = vy1
            vz_tab[j] = vz1
            dv_tab[j], dv_exp[j] = _low3d_scaled_prod((dvx, dvy, dvz))
            vx_tab[j + 1] = T(2) * vx_mid - vx1
            vy_tab[j + 1] = T(2) * vy_mid - vy1
            vz_tab[j + 1] = T(2) * vz_mid - vz1
            dv_tab[j + 1] = dv_tab[j]
            dv_exp[j + 1] = dv_exp[j]
        end
        idx = 0
        @inbounds for ix in 1:nxp
            x0 = xa + (convert(T, ix) - T(0.5)) * dx0
            for iy in 1:nyp
                y0 = ya + (convert(T, iy) - T(0.5)) * dy0
                for iz in 1:nzp
                    z0 = za + (convert(T, iz) - T(0.5)) * dz0
                    for iv in 1:nv
                        vx0 = vx_tab[iv]
                        vy0 = vy_tab[iv]
                        vz0 = vz_tab[iv]
                        fval = convert(T,
                            problem.initial_distribution(x0, y0, z0, vx0, vy0, vz0, p))
                        (isfinite(fval) && fval ≥ zero(T)) || throw(ArgumentError(
                            "initial_distribution must be finite and non-negative, got $fval"))
                        idx += 1
                        X[idx] = x0
                        Y[idx] = y0
                        Z[idx] = z0
                        Vx[idx] = vx0
                        Vy[idx] = vy0
                        Vz[idx] = vz0
                        m, e = _low3d_scaled_prod((fval, dv_tab[iv]))
                        w[idx] = m
                        ew[idx] = e + dv_exp[iv]
                    end
                end
            end
        end
    elseif a.seeding === :halton
        nhalf = np ÷ 2
        @inbounds for i in 1:nhalf
            ux = _radical_inverse(i, 2, T)
            uy = _radical_inverse(i, 3, T)
            uz = _radical_inverse(i, 5, T)
            uvx = _radical_inverse(i, 7, T)
            uvy = _radical_inverse(i, 11, T)
            uvz = _radical_inverse(i, 13, T)
            x1 = xa + ux * Lx
            x2 = xa + (one(T) - ux) * Lx
            y1 = ya + uy * Ly
            y2 = ya + (one(T) - uy) * Ly
            z1 = za + uz * Lz
            z2 = za + (one(T) - uz) * Lz
            vx1, dvx = _map_velocity(uvx, vxa, Lvx, vx_mid, vx_half, beta, sinh_beta)
            vy1, dvy = _map_velocity(uvy, vya, Lvy, vy_mid, vy_half, beta, sinh_beta)
            vz1, dvz = _map_velocity(uvz, vza, Lvz, vz_mid, vz_half, beta, sinh_beta)
            vx2 = T(2) * vx_mid - vx1
            vy2 = T(2) * vy_mid - vy1
            vz2 = T(2) * vz_mid - vz1
            mv, ev = _low3d_scaled_prod((dvx, dvy, dvz))
            f1 = convert(T, problem.initial_distribution(x1, y1, z1, vx1, vy1, vz1, p))
            (isfinite(f1) && f1 ≥ zero(T)) || throw(ArgumentError(
                "initial_distribution must be finite and non-negative, got $f1"))
            f2 = convert(T, problem.initial_distribution(x2, y2, z2, vx2, vy2, vz2, p))
            (isfinite(f2) && f2 ≥ zero(T)) || throw(ArgumentError(
                "initial_distribution must be finite and non-negative, got $f2"))
            j = 2 * i - 1
            X[j] = x1
            Y[j] = y1
            Z[j] = z1
            Vx[j] = vx1
            Vy[j] = vy1
            Vz[j] = vz1
            m1, e1 = _low3d_scaled_prod((f1, mv))
            w[j] = m1
            ew[j] = e1 + ev
            X[j + 1] = x2
            Y[j + 1] = y2
            Z[j + 1] = z2
            Vx[j + 1] = vx2
            Vy[j + 1] = vy2
            Vz[j + 1] = vz2
            m2, e2 = _low3d_scaled_prod((f2, mv))
            w[j + 1] = m2
            ew[j + 1] = e2 + ev
        end
    else
        nxp, nyp, nzp, nvxp, nvyp, nvzp = a.nparticles
        dx0 = Lx / convert(T, nxp)
        dy0 = Ly / convert(T, nyp)
        dz0 = Lz / convert(T, nzp)
        inv_nvx = inv(convert(T, nvxp))
        inv_nvy = inv(convert(T, nvyp))
        inv_nvz = inv(convert(T, nvzp))
        idx = 0
        @inbounds for ix in 1:nxp
            x0 = xa + (convert(T, ix) - T(0.5)) * dx0
            for iy in 1:nyp
                y0 = ya + (convert(T, iy) - T(0.5)) * dy0
                for iz in 1:nzp
                    z0 = za + (convert(T, iz) - T(0.5)) * dz0
                    for ivx in 1:nvxp
                        vx0, dvx = _map_velocity(
                            (convert(T, ivx) - T(0.5)) * inv_nvx, vxa, Lvx, vx_mid,
                            vx_half, beta, sinh_beta)
                        for ivy in 1:nvyp
                            vy0, dvy = _map_velocity(
                                (convert(T, ivy) - T(0.5)) * inv_nvy, vya, Lvy, vy_mid,
                                vy_half, beta, sinh_beta)
                            for ivz in 1:nvzp
                                vz0, dvz = _map_velocity(
                                    (convert(T, ivz) - T(0.5)) * inv_nvz, vza, Lvz,
                                    vz_mid, vz_half, beta, sinh_beta)
                                fval = convert(T,
                                    problem.initial_distribution(
                                        x0, y0, z0, vx0, vy0, vz0, p))
                                (isfinite(fval) && fval ≥ zero(T)) || throw(ArgumentError(
                                    "initial_distribution must be finite and non-negative, got $fval"))
                                idx += 1
                                X[idx] = x0
                                Y[idx] = y0
                                Z[idx] = z0
                                Vx[idx] = vx0
                                Vy[idx] = vy0
                                Vz[idx] = vz0
                                w[idx], ew[idx] = _low3d_scaled_prod((fval, dvx, dvy, dvz))
                            end
                        end
                    end
                end
            end
        end
    end

    _low3d_normalise_weights!(w, ew, vol_x)
    return X, Y, Z, Vx, Vy, Vz, w
end

@noinline function _kronecker_3d_dim_error(name::Symbol, got::NTuple{N, Int},
        expected::NTuple{N, Int}) where {N}
    throw(DimensionMismatch(
        "_apply_kronecker_3d!: $name has size $got, expected $expected"))
end

# 3-mode tensor contraction via BLAS `mul!` over reshaped/viewed buffers:
#   Out[a, b, c] = (add ? Out[a, b, c] : 0) + ∑_{i,j,k} A[a,i] B[b,j] C[c,k] In[i,j,k]
function _apply_kronecker_3d!(Out::Array{T, 3}, Tmp1::Array{T, 3}, Tmp2::Array{T, 3},
        A::Matrix{T}, B::Matrix{T}, C::Matrix{T}, In::Array{T, 3},
        add::Bool = false) where {T <: AbstractFloat}
    dims = size(In)
    size(Out) == dims || _kronecker_3d_dim_error(:Out, size(Out), dims)
    size(Tmp1) == dims || _kronecker_3d_dim_error(:Tmp1, size(Tmp1), dims)
    size(Tmp2) == dims || _kronecker_3d_dim_error(:Tmp2, size(Tmp2), dims)
    nx, ny, nz = dims
    size(A) == (nx, nx) || _kronecker_3d_dim_error(:A, size(A), (nx, nx))
    size(B) == (ny, ny) || _kronecker_3d_dim_error(:B, size(B), (ny, ny))
    size(C) == (nz, nz) || _kronecker_3d_dim_error(:C, size(C), (nz, nz))
    mul!(reshape(Tmp1, nx, ny * nz), A, reshape(In, nx, ny * nz))
    Bt = transpose(B)
    @inbounds for k in 1:nz
        mul!(view(Tmp2, :, :, k), view(Tmp1, :, :, k), Bt)
    end
    β = add ? one(T) : zero(T)
    mul!(reshape(Out, nx * ny, nz), reshape(Tmp2, nx * ny, nz), transpose(C), one(T), β)
    return Out
end

struct _Low3DSpectralPoisson{T <: AbstractFloat, OPINV, OPFWD}
    op_inv::OPINV
    op_fwd::OPFWD
    b1_3d::Array{T, 3}
    G::Array{T, 3}
    Hat::Array{T, 3}
end

struct _Low3DDensePoisson{T <: AbstractFloat}
    Mx::Matrix{T}
    Kx::Matrix{T}
    My::Matrix{T}
    Ky::Matrix{T}
    Mz::Matrix{T}
    Kz::Matrix{T}
    Ux::Matrix{T}
    Uy::Matrix{T}
    Uz::Matrix{T}
    UxT::Matrix{T}
    UyT::Matrix{T}
    UzT::Matrix{T}
    lam_x::Vector{T}
    lam_y::Vector{T}
    lam_z::Vector{T}
    b1_3d::Array{T, 3}
    inv_lam::Array{T, 3}
    G::Array{T, 3}
    Tmp1::Array{T, 3}
    Tmp2::Array{T, 3}
    Hat::Array{T, 3}
end

function _build_low3d_poisson(a::LowFlowMap3DAnsatz{T}) where {T <: AbstractFloat}
    xbasis = a.xbasis
    ybasis = a.ybasis
    zbasis = a.zbasis
    nx = nbasis(xbasis)
    ny = nbasis(ybasis)
    nz = nbasis(zbasis)
    if _can_use_spectral_poisson(T, (xbasis, ybasis, zbasis))
        Mhx, Khx, b1_x = _periodic_1d_circulant_eigen(a.xquadrature)
        Mhy, Khy, b1_y = _periodic_1d_circulant_eigen(a.yquadrature)
        Mhz, Khz, b1_z = _periodic_1d_circulant_eigen(a.zquadrature)
        b1_3d = Array{T, 3}(undef, nx, ny, nz)
        @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
            b1_3d[i, j, k] = b1_x[i] * b1_y[j] * b1_z[k]
        end
        nxh = nx ÷ 2 + 1
        σ_fwd = Array{T, 3}(undef, nxh, ny, nz)
        σ_inv = zeros(T, nxh, ny, nz)
        # Per-axis constant modes are zeroed in `Khx[1]`, `Khy[1]`, `Khz[1]`, so only the
        # (1, 1, 1) DC mode is zero; high-aspect-ratio long-axis modes keep exact reciprocals.
        @inbounds for k in 1:nz, j in 1:ny, i in 1:nxh
            lam = Khx[i] * Mhy[j] * Mhz[k] + Mhx[i] * Khy[j] * Mhz[k] +
                  Mhx[i] * Mhy[j] * Khz[k]
            σ_fwd[i, j, k] = lam
            if !(i == 1 && j == 1 && k == 1)
                σ_inv[i, j, k] = inv(lam)
            end
        end
        op_inv = SpectralOperator(σ_inv, (nx, ny, nz))
        op_fwd = SpectralOperator(σ_fwd, (nx, ny, nz))
        return _Low3DSpectralPoisson(op_inv, op_fwd, b1_3d,
            zeros(T, nx, ny, nz), zeros(T, nx, ny, nz))
    end
    Mx, Kx, b1_x, lam_x, Ux = _periodic_1d_poisson_eigen(a.xquadrature)
    My, Ky, b1_y, lam_y, Uy = _periodic_1d_poisson_eigen(a.yquadrature)
    Mz, Kz, b1_z, lam_z, Uz = _periodic_1d_poisson_eigen(a.zquadrature)
    UxT = Matrix{T}(transpose(Ux))
    UyT = Matrix{T}(transpose(Uy))
    UzT = Matrix{T}(transpose(Uz))
    b1_3d = Array{T, 3}(undef, nx, ny, nz)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        b1_3d[i, j, k] = b1_x[i] * b1_y[j] * b1_z[k]
    end
    # Each axis has one constant mode, its smallest eigenvalue, which is zero up to the rounding of
    # that axis's own spectrum. The eigenvalues of an axis scale as 1/L², so the constant mode is
    # set to zero per axis rather than cut by one threshold on the sum, which on a box with one
    # long axis would also cut that axis's lowest physical modes.
    for lam in (lam_x, lam_y, lam_z)
        lam[argmin(lam)] = zero(T)
    end
    inv_lam = zeros(T, nx, ny, nz)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        s = lam_x[i] + lam_y[j] + lam_z[k]
        if s > zero(T)
            inv_lam[i, j, k] = inv(s)
        end
    end
    return _Low3DDensePoisson(Mx, Kx, My, Ky, Mz, Kz, Ux, Uy, Uz, UxT, UyT, UzT,
        lam_x, lam_y, lam_z, b1_3d, inv_lam,
        zeros(T, nx, ny, nz), zeros(T, nx, ny, nz),
        zeros(T, nx, ny, nz), zeros(T, nx, ny, nz))
end

# Deposit 3D particle weights onto tensor periodic B-splines and solve the zero-mean 3D Poisson
# equation `(Kx ⊗ My ⊗ Mz + Mx ⊗ Ky ⊗ Mz + Mx ⊗ My ⊗ Kz) Phi = b1_3d - R` in place.
# When `compute_residual` is false, skips the Gauss-residual contractions and returns
# `(T(0.5) * ep, zero(T))`.
function _low3d_deposit_and_poisson!(
        Phi::Array{T, 3}, R::Array{T, 3}, G::Array{T, 3},
        Tmp1::Array{T, 3}, Tmp2::Array{T, 3}, Hat::Array{T, 3},
        bx_vals::Vector{T}, by_vals::Vector{T}, bz_vals::Vector{T},
        xbasis, ybasis, zbasis,
        Mx::Matrix{T}, Kx::Matrix{T}, My::Matrix{T}, Ky::Matrix{T},
        Mz::Matrix{T}, Kz::Matrix{T},
        Ux::Matrix{T}, Uy::Matrix{T}, Uz::Matrix{T},
        UxT::Matrix{T}, UyT::Matrix{T}, UzT::Matrix{T},
        lam_x::Vector{T}, lam_y::Vector{T}, lam_z::Vector{T},
        b1_3d::Array{T, 3}, inv_lam::Array{T, 3},
        X::Vector{T}, Y::Vector{T}, Z::Vector{T}, w::Vector{T};
        compute_residual::Bool = true) where {T <: AbstractFloat}
    dx = degree(xbasis)
    dy = degree(ybasis)
    dz = degree(zbasis)
    nx, ny, nz = size(Phi)
    fill!(R, zero(T))
    @inbounds for p in eachindex(X, Y, Z, w)
        jx0 = evaluate_all!(bx_vals, xbasis, X[p])
        jy0 = evaluate_all!(by_vals, ybasis, Y[p])
        jz0 = evaluate_all!(bz_vals, zbasis, Z[p])
        wp = w[p]
        for kz in 0:dz
            iz = basis_index(zbasis, jz0 + kz)
            wvz = wp * bz_vals[kz + 1]
            for ky in 0:dy
                iy = basis_index(ybasis, jy0 + ky)
                wvyz = wvz * by_vals[ky + 1]
                for kx in 0:dx
                    ix = basis_index(xbasis, jx0 + kx)
                    R[ix, iy, iz] += wvyz * bx_vals[kx + 1]
                end
            end
        end
    end
    @inbounds for idx in eachindex(G, b1_3d, R)
        G[idx] = b1_3d[idx] - R[idx]
    end
    _apply_kronecker_3d!(Hat, Tmp1, Tmp2, UxT, UyT, UzT, G, false)
    ep = zero(T)
    @inbounds for c in 1:nz, b in 1:ny, a in 1:nx
        il = inv_lam[a, b, c]
        ph = Hat[a, b, c] * il
        Hat[a, b, c] = ph
        if il > zero(T)
            ep += (lam_x[a] + lam_y[b] + lam_z[c]) * ph * ph
        end
    end
    _apply_kronecker_3d!(Phi, Tmp1, Tmp2, Ux, Uy, Uz, Hat, false)
    if !compute_residual
        return T(0.5) * ep, zero(T)
    end
    # Exact 3D discrete Gauss residual
    _apply_kronecker_3d!(Hat, Tmp1, Tmp2, Kx, My, Mz, Phi, false)
    _apply_kronecker_3d!(Hat, Tmp1, Tmp2, Mx, Ky, Mz, Phi, true)
    _apply_kronecker_3d!(Hat, Tmp1, Tmp2, Mx, My, Kz, Phi, true)
    g_res = zero(T)
    @inbounds for idx in eachindex(Hat, G)
        r = abs(Hat[idx] - G[idx])
        if r > g_res
            g_res = r
        end
    end
    return T(0.5) * ep, g_res
end

function _low3d_deposit_and_poisson!(
        Phi::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, by_vals::Vector{T}, bz_vals::Vector{T},
        xbasis, ybasis, zbasis, poisson::_Low3DDensePoisson{T},
        X::Vector{T}, Y::Vector{T}, Z::Vector{T}, w::Vector{T};
        compute_residual::Bool = true) where {T <: AbstractFloat}
    return _low3d_deposit_and_poisson!(
        Phi, R, poisson.G, poisson.Tmp1, poisson.Tmp2, poisson.Hat,
        bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis,
        poisson.Mx, poisson.Kx, poisson.My, poisson.Ky, poisson.Mz, poisson.Kz,
        poisson.Ux, poisson.Uy, poisson.Uz, poisson.UxT, poisson.UyT, poisson.UzT,
        poisson.lam_x, poisson.lam_y, poisson.lam_z, poisson.b1_3d, poisson.inv_lam,
        X, Y, Z, w; compute_residual)
end

function _low3d_deposit_and_poisson!(
        Phi::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, by_vals::Vector{T}, bz_vals::Vector{T},
        xbasis, ybasis, zbasis, poisson::_Low3DSpectralPoisson{T},
        X::Vector{T}, Y::Vector{T}, Z::Vector{T}, w::Vector{T};
        compute_residual::Bool = true) where {T <: AbstractFloat}
    dx = degree(xbasis)
    dy = degree(ybasis)
    dz = degree(zbasis)
    fill!(R, zero(T))
    @inbounds for p in eachindex(X, Y, Z, w)
        jx0 = evaluate_all!(bx_vals, xbasis, X[p])
        jy0 = evaluate_all!(by_vals, ybasis, Y[p])
        jz0 = evaluate_all!(bz_vals, zbasis, Z[p])
        wp = w[p]
        for kz in 0:dz
            iz = basis_index(zbasis, jz0 + kz)
            wvz = wp * bz_vals[kz + 1]
            for ky in 0:dy
                iy = basis_index(ybasis, jy0 + ky)
                wvyz = wvz * by_vals[ky + 1]
                for kx in 0:dx
                    ix = basis_index(xbasis, jx0 + kx)
                    R[ix, iy, iz] += wvyz * bx_vals[kx + 1]
                end
            end
        end
    end
    G = poisson.G
    b1_3d = poisson.b1_3d
    @inbounds for idx in eachindex(G, b1_3d, R)
        G[idx] = b1_3d[idx] - R[idx]
    end
    mul!(Phi, poisson.op_inv, G)
    if !compute_residual
        ep = zero(T)
        @inbounds for idx in eachindex(Phi, G)
            ep += Phi[idx] * G[idx]
        end
        return T(0.5) * ep, zero(T)
    end
    Hat = poisson.Hat
    mul!(Hat, poisson.op_fwd, Phi)
    ep = zero(T)
    g_res = zero(T)
    @inbounds for idx in eachindex(Phi, Hat, G)
        hval = Hat[idx]
        r = abs(hval - G[idx])
        if r > g_res
            g_res = r
        end
        ep += Phi[idx] * hval
    end
    return T(0.5) * ep, g_res
end

# Evaluate `∇ϕ(x, y, z) = (∂ₓϕ, ∂_yϕ, ∂_zϕ)` at a single point with zero heap allocations.
@inline function _low3d_eval_grad_point!(
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis, Phi::Array{T, 3},
        x::T, y::T, z::T) where {T <: AbstractFloat}
    dx = degree(xbasis)
    dy = degree(ybasis)
    dz = degree(zbasis)
    jx0 = evaluate_all!(bx_vals, xbasis, x)
    evaluate_all!(dbx_vals, xbasis, x, 1)
    jy0 = evaluate_all!(by_vals, ybasis, y)
    evaluate_all!(dby_vals, ybasis, y, 1)
    jz0 = evaluate_all!(bz_vals, zbasis, z)
    evaluate_all!(dbz_vals, zbasis, z, 1)
    gx = zero(T)
    gy = zero(T)
    gz = zero(T)
    @inbounds for kz in 0:dz
        iz = basis_index(zbasis, jz0 + kz)
        vzk = bz_vals[kz + 1]
        dvzk = dbz_vals[kz + 1]
        sxy = zero(T)
        sgx_y = zero(T)
        sgy_y = zero(T)
        for ky in 0:dy
            iy = basis_index(ybasis, jy0 + ky)
            vyk = by_vals[ky + 1]
            dvyk = dby_vals[ky + 1]
            sx = zero(T)
            sgx = zero(T)
            for kx in 0:dx
                ix = basis_index(xbasis, jx0 + kx)
                pijk = Phi[ix, iy, iz]
                sx += pijk * bx_vals[kx + 1]
                sgx += pijk * dbx_vals[kx + 1]
            end
            sxy += sx * vyk
            sgx_y += sgx * vyk
            sgy_y += sx * dvyk
        end
        gx += sgx_y * vzk
        gy += sgy_y * vzk
        gz += sxy * dvzk
    end
    return gx, gy, gz
end

# A start on a break with a negative direction enters the cell-split loop with a zero-length first
# sub-segment, which steps into the cell on the left.
@inline function _low3d_init_axis(
        x0::T, breaks::Vector{T}, a::T, b::T, L::T) where {T <: AbstractFloat}
    nc = length(breaks) - 1
    cur = a + mod(x0 - a, L)
    if cur ≥ b
        cur = a
    end
    return cur, clamp(searchsortedlast(breaks, cur), 1, nc)
end

@inline function _low3d_step_axis(cur::T, ic::Int, d::T, dtau::T, hit::Bool,
        breaks::Vector{T}, a::T, b::T) where {T <: AbstractFloat}
    if !hit
        return cur + dtau * d, ic
    end
    nc = length(breaks) - 1
    @inbounds if d > zero(T)
        ic += 1
        if ic > nc
            return a, 1
        else
            return breaks[ic], ic
        end
    else
        if ic == 1
            return b, nc
        else
            return breaks[ic], ic - 1
        end
    end
end

# Exact 3D cell-split Gauss–Legendre line average of `∇ϕ` along `(x0, y0, z0) → (x1, y1, z1)`.
function _low3d_eval_grad_cellsplit!(
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis,
        breaks_x::Vector{T}, breaks_y::Vector{T}, breaks_z::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, Phi::Array{T, 3},
        x0::T, y0::T, z0::T, x1::T, y1::T, z1::T,
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T, za::T, zb::T, Lz::T) where {T <:
                                                                              AbstractFloat}
    dx = x1 - x0
    dy = y1 - y0
    dz = z1 - z0
    # Each displacement is compared with the rounding of its own axis: a scale shared across
    # axes would take a move across a knot on a short axis for a stationary path.
    if abs(dx) ≤ T(16) * eps(T) * max(Lx, abs(x0), one(T)) &&
       abs(dy) ≤ T(16) * eps(T) * max(Ly, abs(y0), one(T)) &&
       abs(dz) ≤ T(16) * eps(T) * max(Lz, abs(z0), one(T))
        return _low3d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
            xbasis, ybasis, zbasis, Phi,
            T(0.5) * (x0 + x1), T(0.5) * (y0 + y1), T(0.5) * (z0 + z1))
    end
    cur_x, ix = _low3d_init_axis(x0, breaks_x, xa, xb, Lx)
    cur_y, iy = _low3d_init_axis(y0, breaks_y, ya, yb, Ly)
    cur_z, iz = _low3d_init_axis(z0, breaks_z, za, zb, Lz)

    tau = zero(T)
    acc_x = zero(T)
    acc_y = zero(T)
    acc_z = zero(T)
    inf_T = typemax(T)
    @inbounds while tau < one(T)
        dtau_x = dx > zero(T) ? (breaks_x[ix + 1] - cur_x) / dx :
                 (dx < zero(T) ? (cur_x - breaks_x[ix]) / (-dx) : inf_T)
        dtau_y = dy > zero(T) ? (breaks_y[iy + 1] - cur_y) / dy :
                 (dy < zero(T) ? (cur_y - breaks_y[iy]) / (-dy) : inf_T)
        dtau_z = dz > zero(T) ? (breaks_z[iz + 1] - cur_z) / dz :
                 (dz < zero(T) ? (cur_z - breaks_z[iz]) / (-dz) : inf_T)
        rem = one(T) - tau
        dtau = min(rem, dtau_x, dtau_y, dtau_z)
        if dtau > zero(T)
            half = T(0.5) * dtau
            mid = tau + half
            sx = zero(T)
            sy = zero(T)
            sz = zero(T)
            for q in eachindex(gl_xi, gl_w)
                tq = mid + half * gl_xi[q]
                gx, gy, gz = _low3d_eval_grad_point!(
                    bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                    xbasis, ybasis, zbasis, Phi,
                    x0 + tq * dx, y0 + tq * dy, z0 + tq * dz)
                wq = gl_w[q]
                sx += wq * gx
                sy += wq * gy
                sz += wq * gz
            end
            acc_x += half * sx
            acc_y += half * sy
            acc_z += half * sz
        end
        tau_next = tau + dtau
        if tau_next ≥ one(T) - T(16) * eps(T) || dtau == rem
            break
        end
        # A crossing below half an ulp of `tau` leaves `tau` in place, and a path that crosses
        # every cell that way never ends. A zero-length face transition stays valid.
        (tau_next > tau || iszero(dtau)) || throw(ArgumentError(
            "a characteristic crosses a cell in a fraction of the step that $T cannot " *
            "resolve; reduce the timestep"))
        tau = tau_next
        cur_x, ix = _low3d_step_axis(cur_x, ix, dx, dtau, dtau == dtau_x, breaks_x, xa, xb)
        cur_y, iy = _low3d_step_axis(cur_y, iy, dy, dtau, dtau == dtau_y, breaks_y, ya, yb)
        cur_z, iz = _low3d_step_axis(cur_z, iz, dz, dtau, dtau == dtau_z, breaks_z, za, zb)
    end
    return acc_x, acc_y, acc_z
end

function _low3d_kinetic_and_momentum(
        w::Vector{T}, Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T}) where {T <:
                                                                          AbstractFloat}
    ek = zero(T)
    px = zero(T)
    py = zero(T)
    pz = zero(T)
    @inbounds for p in eachindex(w, Vx, Vy, Vz)
        wp = w[p]
        vx = Vx[p]
        vy = Vy[p]
        vz = Vz[p]
        ek += wp * (vx * vx + vy * vy + vz * vz)
        px += wp * vx
        py += wp * vy
        pz += wp * vz
    end
    return T(0.5) * ek, px, py, pz
end

function _low3d_step_midpoint!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        Xb::Vector{T}, Yb::Vector{T}, Zb::Vector{T},
        Fx::Vector{T}, Fy::Vector{T}, Fz::Vector{T},
        Phi::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis, poisson::PO, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, za::T, Lz::T,
        h::T, tol::T, max_iters::Int, record_step::Bool = true,
        need_final_phi::Bool = false) where {T <: AbstractFloat, PO}
    half_h = T(0.5) * h
    quarter_h2 = T(0.25) * h * h
    @inbounds for p in eachindex(X, Y, Z, Vx, Vy, Vz, Xb, Yb, Zb, Fx, Fy, Fz)
        Xb[p] = X[p] + half_h * Vx[p]
        Yb[p] = Y[p] + half_h * Vy[p]
        Zb[p] = Z[p] + half_h * Vz[p]
        Fx[p] = zero(T)
        Fy[p] = zero(T)
        Fz[p] = zero(T)
    end
    iters = 0
    step_conv = false
    for k in 1:max_iters
        iters = k
        _low3d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            Xb, Yb, Zb, w; compute_residual = false)
        # The change of the displacement X̄ - X is `h²/4` times the change of ∇ϕ̄, which carries
        # no rounding of `|X|`, so the test stays meaningful far from the origin.
        max_diff = zero(T)
        @inbounds for p in eachindex(X, Y, Z, Vx, Vy, Vz, Xb, Yb, Zb, Fx, Fy, Fz)
            fx, fy, fz = _low3d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, Phi, Xb[p], Yb[p], Zb[p])
            d = quarter_h2 * max(abs(fx - Fx[p]), abs(fy - Fy[p]), abs(fz - Fz[p]))
            if d > max_diff
                max_diff = d
            end
            Fx[p] = fx
            Fy[p] = fy
            Fz[p] = fz
            Xb[p] = X[p] + half_h * Vx[p] + quarter_h2 * fx
            Yb[p] = Y[p] + half_h * Vy[p] + quarter_h2 * fy
            Zb[p] = Z[p] + half_h * Vz[p] + quarter_h2 * fz
        end
        if max_diff ≤ tol
            step_conv = true
            break
        end
    end
    return _low3d_midpoint_finish!(
        X, Y, Z, Vx, Vy, Vz, Xb, Yb, Zb, Phi, R,
        bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
        xbasis, ybasis, zbasis, poisson, w, xa, Lx, ya, Ly, za, Lz, h, half_h,
        iters, step_conv, record_step, need_final_phi)
end

function _low3d_midpoint_finish!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        Xb::Vector{T}, Yb::Vector{T}, Zb::Vector{T},
        Phi::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis, poisson::PO, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, za::T, Lz::T, h::T, half_h::T,
        iters::Int, step_conv::Bool, record_step::Bool,
        need_final_phi::Bool) where {T <: AbstractFloat, PO}
    _, step_g = _low3d_deposit_and_poisson!(
        Phi, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
        Xb, Yb, Zb, w; compute_residual = record_step)
    @inbounds for p in eachindex(X, Y, Z, Vx, Vy, Vz, Xb, Yb, Zb)
        fx, fy, fz = _low3d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
            xbasis, ybasis, zbasis, Phi, Xb[p], Yb[p], Zb[p])
        X[p] = xa + mod(X[p] + h * (Vx[p] + half_h * fx) - xa, Lx)
        Y[p] = ya + mod(Y[p] + h * (Vy[p] + half_h * fy) - ya, Ly)
        Z[p] = za + mod(Z[p] + h * (Vz[p] + half_h * fz) - za, Lz)
        Vx[p] += h * fx
        Vy[p] += h * fy
        Vz[p] += h * fz
    end
    if record_step
        ep, gp = _low3d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X, Y, Z, w; compute_residual = true)
        step_g = max(step_g, gp)
        ek, px, py, pz = _low3d_kinetic_and_momentum(w, Vx, Vy, Vz)
        return ep, ek, px, py, pz, step_g, iters, step_conv
    elseif need_final_phi
        _low3d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X, Y, Z, w; compute_residual = false)
    end
    return zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), iters, step_conv
end

function _low3d_step_midpoint!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        Xb::Vector{T}, Yb::Vector{T}, Zb::Vector{T},
        Fx::Vector{T}, Fy::Vector{T}, Fz::Vector{T},
        Phi::Array{T, 3}, R::Array{T, 3}, G::Array{T, 3},
        Tmp1::Array{T, 3}, Tmp2::Array{T, 3}, Hat::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis,
        Mx::Matrix{T}, Kx::Matrix{T}, My::Matrix{T}, Ky::Matrix{T},
        Mz::Matrix{T}, Kz::Matrix{T},
        Ux::Matrix{T}, Uy::Matrix{T}, Uz::Matrix{T},
        UxT::Matrix{T}, UyT::Matrix{T}, UzT::Matrix{T},
        lam_x::Vector{T}, lam_y::Vector{T}, lam_z::Vector{T},
        b1_3d::Array{T, 3}, inv_lam::Array{T, 3}, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, za::T, Lz::T,
        h::T, tol::T, max_iters::Int) where {T <: AbstractFloat}
    poisson = _Low3DDensePoisson(
        Mx, Kx, My, Ky, Mz, Kz, Ux, Uy, Uz, UxT, UyT, UzT,
        lam_x, lam_y, lam_z, b1_3d, inv_lam, G, Tmp1, Tmp2, Hat)
    return _low3d_step_midpoint!(
        X, Y, Z, Vx, Vy, Vz, Xb, Yb, Zb, Fx, Fy, Fz, Phi, R,
        bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
        xbasis, ybasis, zbasis, poisson, w, xa, Lx, ya, Ly, za, Lz,
        h, tol, max_iters, true, false)
end

function _low3d_step_energy_conserving!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Z1::Vector{T},
        Fx::Vector{T}, Fy::Vector{T}, Fz::Vector{T},
        Phi0::Array{T, 3}, Phi1::Array{T, 3}, Phi_avg::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis,
        breaks_x::Vector{T}, breaks_y::Vector{T}, breaks_z::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, poisson::PO, w::Vector{T},
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T, za::T, zb::T, Lz::T,
        h::T, tol::T, max_iters::Int,
        record_step::Bool = true) where {T <: AbstractFloat, PO}
    half_h2 = T(0.5) * h * h
    @inbounds for p in eachindex(X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, Fx, Fy, Fz)
        fx0, fy0, fz0 = _low3d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
            xbasis, ybasis, zbasis, Phi0, X[p], Y[p], Z[p])
        Fx[p] = fx0
        Fy[p] = fy0
        Fz[p] = fz0
        X1[p] = X[p] + h * Vx[p] + half_h2 * fx0
        Y1[p] = Y[p] + h * Vy[p] + half_h2 * fy0
        Z1[p] = Z[p] + h * Vz[p] + half_h2 * fz0
    end
    iters = 0
    step_conv = false
    for k in 1:max_iters
        iters = k
        _low3d_deposit_and_poisson!(
            Phi1, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X1, Y1, Z1, w; compute_residual = false)
        @inbounds for idx in eachindex(Phi0, Phi1, Phi_avg)
            Phi_avg[idx] = T(0.5) * (Phi0[idx] + Phi1[idx])
        end
        # The change of the displacement X₁ - X is `h²/2` times the change of the path average,
        # which carries no rounding of `|X|`, so the test stays meaningful far from the origin.
        max_diff = zero(T)
        @inbounds for p in eachindex(X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, Fx, Fy, Fz)
            fx, fy, fz = _low3d_eval_grad_cellsplit!(
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, breaks_x, breaks_y, breaks_z,
                gl_xi, gl_w, Phi_avg, X[p], Y[p], Z[p], X1[p], Y1[p], Z1[p],
                xa, xb, Lx, ya, yb, Ly, za, zb, Lz)
            d = half_h2 * max(abs(fx - Fx[p]), abs(fy - Fy[p]), abs(fz - Fz[p]))
            if d > max_diff
                max_diff = d
            end
            Fx[p] = fx
            Fy[p] = fy
            Fz[p] = fz
            X1[p] = X[p] + h * Vx[p] + half_h2 * fx
            Y1[p] = Y[p] + h * Vy[p] + half_h2 * fy
            Z1[p] = Z[p] + h * Vz[p] + half_h2 * fz
        end
        if max_diff ≤ tol
            step_conv = true
            break
        end
    end
    return _low3d_energy_conserving_finish!(
        X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, Phi0, Phi1, Phi_avg, R,
        bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
        xbasis, ybasis, zbasis, breaks_x, breaks_y, breaks_z, gl_xi, gl_w,
        poisson, w, xa, xb, Lx, ya, yb, Ly, za, zb, Lz, h,
        iters, step_conv, record_step)
end

function _low3d_energy_conserving_finish!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Z1::Vector{T},
        Phi0::Array{T, 3}, Phi1::Array{T, 3}, Phi_avg::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis,
        breaks_x::Vector{T}, breaks_y::Vector{T}, breaks_z::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, poisson::PO, w::Vector{T},
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T, za::T, zb::T, Lz::T, h::T,
        iters::Int, step_conv::Bool, record_step::Bool) where {T <: AbstractFloat, PO}
    ep, step_g = _low3d_deposit_and_poisson!(
        Phi1, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
        X1, Y1, Z1, w; compute_residual = record_step)
    @inbounds for idx in eachindex(Phi0, Phi1, Phi_avg)
        Phi_avg[idx] = T(0.5) * (Phi0[idx] + Phi1[idx])
    end
    @inbounds for p in eachindex(X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1)
        fx, fy, fz = _low3d_eval_grad_cellsplit!(
            bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
            xbasis, ybasis, zbasis, breaks_x, breaks_y, breaks_z,
            gl_xi, gl_w, Phi_avg, X[p], Y[p], Z[p], X1[p], Y1[p], Z1[p],
            xa, xb, Lx, ya, yb, Ly, za, zb, Lz)
        X[p] = xa + mod(X1[p] - xa, Lx)
        Y[p] = ya + mod(Y1[p] - ya, Ly)
        Z[p] = za + mod(Z1[p] - za, Lz)
        Vx[p] += h * fx
        Vy[p] += h * fy
        Vz[p] += h * fz
    end
    copyto!(Phi0, Phi1)
    if record_step
        ek, px, py, pz = _low3d_kinetic_and_momentum(w, Vx, Vy, Vz)
        return ep, ek, px, py, pz, step_g, iters, step_conv
    end
    return zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), iters, step_conv
end

function _low3d_step_energy_conserving!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Z1::Vector{T},
        Fx::Vector{T}, Fy::Vector{T}, Fz::Vector{T},
        Phi0::Array{T, 3}, Phi1::Array{T, 3}, Phi_avg::Array{T, 3},
        R::Array{T, 3}, G::Array{T, 3},
        Tmp1::Array{T, 3}, Tmp2::Array{T, 3}, Hat::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis,
        breaks_x::Vector{T}, breaks_y::Vector{T}, breaks_z::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T},
        Mx::Matrix{T}, Kx::Matrix{T}, My::Matrix{T}, Ky::Matrix{T},
        Mz::Matrix{T}, Kz::Matrix{T},
        Ux::Matrix{T}, Uy::Matrix{T}, Uz::Matrix{T},
        UxT::Matrix{T}, UyT::Matrix{T}, UzT::Matrix{T},
        lam_x::Vector{T}, lam_y::Vector{T}, lam_z::Vector{T},
        b1_3d::Array{T, 3}, inv_lam::Array{T, 3}, w::Vector{T},
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T, za::T, zb::T, Lz::T,
        h::T, tol::T, max_iters::Int) where {T <: AbstractFloat}
    poisson = _Low3DDensePoisson(
        Mx, Kx, My, Ky, Mz, Kz, Ux, Uy, Uz, UxT, UyT, UzT,
        lam_x, lam_y, lam_z, b1_3d, inv_lam, G, Tmp1, Tmp2, Hat)
    return _low3d_step_energy_conserving!(
        X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, Fx, Fy, Fz, Phi0, Phi1, Phi_avg, R,
        bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
        xbasis, ybasis, zbasis, breaks_x, breaks_y, breaks_z, gl_xi, gl_w,
        poisson, w, xa, xb, Lx, ya, yb, Ly, za, zb, Lz, h, tol, max_iters, true)
end

function _low3d_step_gauss4!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Z1::Vector{T},
        X2::Vector{T}, Y2::Vector{T}, Z2::Vector{T},
        Fx1::Vector{T}, Fy1::Vector{T}, Fz1::Vector{T},
        Fx2::Vector{T}, Fy2::Vector{T}, Fz2::Vector{T},
        Phi::Array{T, 3}, Phi1::Array{T, 3}, Phi2::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis, poisson::PO, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, za::T, Lz::T,
        h::T, tol::T, max_iters::Int, record_step::Bool = true,
        need_final_phi::Bool = false) where {T <: AbstractFloat, PO}
    s3 = sqrt(T(3))
    c1 = T(0.5) - s3 / T(6)
    c2 = T(0.5) + s3 / T(6)
    a2_11 = one(T) / T(24)
    a2_12 = one(T) / T(8) - s3 / T(12)
    a2_21 = one(T) / T(8) + s3 / T(12)
    a2_22 = a2_11
    ba1 = T(0.25) + s3 / T(12)
    ba2 = T(0.25) - s3 / T(12)
    c1h = c1 * h
    c2h = c2 * h
    h2 = h * h
    half_h = T(0.5) * h

    @inbounds for p in eachindex(X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, X2, Y2, Z2,
        Fx1, Fy1, Fz1, Fx2, Fy2, Fz2)
        X1[p] = X[p] + c1h * Vx[p]
        Y1[p] = Y[p] + c1h * Vy[p]
        Z1[p] = Z[p] + c1h * Vz[p]
        X2[p] = X[p] + c2h * Vx[p]
        Y2[p] = Y[p] + c2h * Vy[p]
        Z2[p] = Z[p] + c2h * Vz[p]
        Fx1[p] = zero(T)
        Fy1[p] = zero(T)
        Fz1[p] = zero(T)
        Fx2[p] = zero(T)
        Fy2[p] = zero(T)
        Fz2[p] = zero(T)
    end
    iters = 0
    step_conv = false
    for k in 1:max_iters
        iters = k
        _low3d_deposit_and_poisson!(
            Phi1, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X1, Y1, Z1, w; compute_residual = false)
        _low3d_deposit_and_poisson!(
            Phi2, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X2, Y2, Z2, w; compute_residual = false)
        # The change of each stage displacement Xᵢ - X is `h²` times the change of `A² F`,
        # which carries no rounding of `|X|`, so the test stays meaningful far from the origin.
        max_diff = zero(T)
        @inbounds for p in eachindex(X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, X2, Y2, Z2,
            Fx1, Fy1, Fz1, Fx2, Fy2, Fz2)
            fx1, fy1, fz1 = _low3d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, Phi1, X1[p], Y1[p], Z1[p])
            fx2, fy2, fz2 = _low3d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, Phi2, X2[p], Y2[p], Z2[p])
            dfx1 = fx1 - Fx1[p]
            dfy1 = fy1 - Fy1[p]
            dfz1 = fz1 - Fz1[p]
            dfx2 = fx2 - Fx2[p]
            dfy2 = fy2 - Fy2[p]
            dfz2 = fz2 - Fz2[p]
            d = h2 *
                max(abs(a2_11 * dfx1 + a2_12 * dfx2), abs(a2_11 * dfy1 + a2_12 * dfy2),
                abs(a2_11 * dfz1 + a2_12 * dfz2), abs(a2_21 * dfx1 + a2_22 * dfx2),
                abs(a2_21 * dfy1 + a2_22 * dfy2), abs(a2_21 * dfz1 + a2_22 * dfz2))
            if d > max_diff
                max_diff = d
            end
            Fx1[p] = fx1
            Fy1[p] = fy1
            Fz1[p] = fz1
            Fx2[p] = fx2
            Fy2[p] = fy2
            Fz2[p] = fz2
            X1[p] = X[p] + c1h * Vx[p] + h2 * (a2_11 * fx1 + a2_12 * fx2)
            Y1[p] = Y[p] + c1h * Vy[p] + h2 * (a2_11 * fy1 + a2_12 * fy2)
            Z1[p] = Z[p] + c1h * Vz[p] + h2 * (a2_11 * fz1 + a2_12 * fz2)
            X2[p] = X[p] + c2h * Vx[p] + h2 * (a2_21 * fx1 + a2_22 * fx2)
            Y2[p] = Y[p] + c2h * Vy[p] + h2 * (a2_21 * fy1 + a2_22 * fy2)
            Z2[p] = Z[p] + c2h * Vz[p] + h2 * (a2_21 * fz1 + a2_22 * fz2)
        end
        if max_diff ≤ tol
            step_conv = true
            break
        end
    end
    return _low3d_gauss4_finish!(
        X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, X2, Y2, Z2, Phi, Phi1, Phi2, R,
        bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
        xbasis, ybasis, zbasis, poisson, w, xa, Lx, ya, Ly, za, Lz,
        h, h2, half_h, ba1, ba2, iters, step_conv, record_step, need_final_phi)
end

function _low3d_gauss4_finish!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Z1::Vector{T},
        X2::Vector{T}, Y2::Vector{T}, Z2::Vector{T},
        Phi::Array{T, 3}, Phi1::Array{T, 3}, Phi2::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis, poisson::PO, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, za::T, Lz::T,
        h::T, h2::T, half_h::T, ba1::T, ba2::T,
        iters::Int, step_conv::Bool, record_step::Bool,
        need_final_phi::Bool) where {T <: AbstractFloat, PO}
    _, g1 = _low3d_deposit_and_poisson!(
        Phi1, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
        X1, Y1, Z1, w; compute_residual = record_step)
    _, g2 = _low3d_deposit_and_poisson!(
        Phi2, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
        X2, Y2, Z2, w; compute_residual = record_step)
    step_g = max(g1, g2)
    @inbounds for p in eachindex(X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, X2, Y2, Z2)
        fx1, fy1, fz1 = _low3d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
            xbasis, ybasis, zbasis, Phi1, X1[p], Y1[p], Z1[p])
        fx2, fy2, fz2 = _low3d_eval_grad_point!(
            bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
            xbasis, ybasis, zbasis, Phi2, X2[p], Y2[p], Z2[p])
        X[p] = xa + mod(X[p] + h * Vx[p] + h2 * (ba1 * fx1 + ba2 * fx2) - xa, Lx)
        Y[p] = ya + mod(Y[p] + h * Vy[p] + h2 * (ba1 * fy1 + ba2 * fy2) - ya, Ly)
        Z[p] = za + mod(Z[p] + h * Vz[p] + h2 * (ba1 * fz1 + ba2 * fz2) - za, Lz)
        Vx[p] += half_h * (fx1 + fx2)
        Vy[p] += half_h * (fy1 + fy2)
        Vz[p] += half_h * (fz1 + fz2)
    end
    if record_step
        ep, gp = _low3d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X, Y, Z, w; compute_residual = true)
        step_g = max(step_g, gp)
        ek, px, py, pz = _low3d_kinetic_and_momentum(w, Vx, Vy, Vz)
        return ep, ek, px, py, pz, step_g, iters, step_conv
    elseif need_final_phi
        _low3d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X, Y, Z, w; compute_residual = false)
    end
    return zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), iters, step_conv
end

function _low3d_step_gauss4!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Z1::Vector{T},
        X2::Vector{T}, Y2::Vector{T}, Z2::Vector{T},
        Fx1::Vector{T}, Fy1::Vector{T}, Fz1::Vector{T},
        Fx2::Vector{T}, Fy2::Vector{T}, Fz2::Vector{T},
        Phi::Array{T, 3}, Phi1::Array{T, 3}, Phi2::Array{T, 3},
        R::Array{T, 3}, G::Array{T, 3},
        Tmp1::Array{T, 3}, Tmp2::Array{T, 3}, Hat::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis,
        Mx::Matrix{T}, Kx::Matrix{T}, My::Matrix{T}, Ky::Matrix{T},
        Mz::Matrix{T}, Kz::Matrix{T},
        Ux::Matrix{T}, Uy::Matrix{T}, Uz::Matrix{T},
        UxT::Matrix{T}, UyT::Matrix{T}, UzT::Matrix{T},
        lam_x::Vector{T}, lam_y::Vector{T}, lam_z::Vector{T},
        b1_3d::Array{T, 3}, inv_lam::Array{T, 3}, w::Vector{T},
        xa::T, Lx::T, ya::T, Ly::T, za::T, Lz::T,
        h::T, tol::T, max_iters::Int) where {T <: AbstractFloat}
    poisson = _Low3DDensePoisson(
        Mx, Kx, My, Ky, Mz, Kz, Ux, Uy, Uz, UxT, UyT, UzT,
        lam_x, lam_y, lam_z, b1_3d, inv_lam, G, Tmp1, Tmp2, Hat)
    return _low3d_step_gauss4!(
        X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, X2, Y2, Z2,
        Fx1, Fy1, Fz1, Fx2, Fy2, Fz2, Phi, Phi1, Phi2, R,
        bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
        xbasis, ybasis, zbasis, poisson, w, xa, Lx, ya, Ly, za, Lz,
        h, tol, max_iters, true, false)
end

function _make_low3d_midpoint_residual!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        Xb::Vector{T}, Yb::Vector{T}, Zb::Vector{T},
        Phi::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis, poisson::PO, w::Vector{T},
        half_h::T, quarter_h2::T) where {T <: AbstractFloat, PO}
    np = length(X)
    return function (res::Vector{T}, δ::Vector{T}, ::Any)
        @inbounds for p in 1:np
            Xb[p] = X[p] + δ[p]
            Yb[p] = Y[p] + δ[np + p]
            Zb[p] = Z[p] + δ[2 * np + p]
        end
        _low3d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            Xb, Yb, Zb, w; compute_residual = false)
        @inbounds for p in 1:np
            fx, fy, fz = _low3d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, Phi, Xb[p], Yb[p], Zb[p])
            res[p] = δ[p] - (half_h * Vx[p] + quarter_h2 * fx)
            res[np + p] = δ[np + p] - (half_h * Vy[p] + quarter_h2 * fy)
            res[2 * np + p] = δ[2 * np + p] - (half_h * Vz[p] + quarter_h2 * fz)
        end
        return res
    end
end

function _make_low3d_ec_residual!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Z1::Vector{T},
        Phi0::Array{T, 3}, Phi1::Array{T, 3}, Phi_avg::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis,
        breaks_x::Vector{T}, breaks_y::Vector{T}, breaks_z::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, poisson::PO, w::Vector{T},
        xa::T, xb::T, Lx::T, ya::T, yb::T, Ly::T, za::T, zb::T, Lz::T,
        h::T, half_h2::T) where {T <: AbstractFloat, PO}
    np = length(X)
    return function (res::Vector{T}, δ::Vector{T}, ::Any)
        @inbounds for p in 1:np
            X1[p] = X[p] + δ[p]
            Y1[p] = Y[p] + δ[np + p]
            Z1[p] = Z[p] + δ[2 * np + p]
        end
        _low3d_deposit_and_poisson!(
            Phi1, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X1, Y1, Z1, w; compute_residual = false)
        @inbounds for idx in eachindex(Phi0, Phi1, Phi_avg)
            Phi_avg[idx] = T(0.5) * (Phi0[idx] + Phi1[idx])
        end
        @inbounds for p in 1:np
            fx, fy, fz = _low3d_eval_grad_cellsplit!(
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, breaks_x, breaks_y, breaks_z,
                gl_xi, gl_w, Phi_avg, X[p], Y[p], Z[p], X1[p], Y1[p], Z1[p],
                xa, xb, Lx, ya, yb, Ly, za, zb, Lz)
            res[p] = δ[p] - (h * Vx[p] + half_h2 * fx)
            res[np + p] = δ[np + p] - (h * Vy[p] + half_h2 * fy)
            res[2 * np + p] = δ[2 * np + p] - (h * Vz[p] + half_h2 * fz)
        end
        return res
    end
end

function _make_low3d_gauss4_residual!(
        X::Vector{T}, Y::Vector{T}, Z::Vector{T},
        Vx::Vector{T}, Vy::Vector{T}, Vz::Vector{T},
        X1::Vector{T}, Y1::Vector{T}, Z1::Vector{T},
        X2::Vector{T}, Y2::Vector{T}, Z2::Vector{T},
        Phi1::Array{T, 3}, Phi2::Array{T, 3}, R::Array{T, 3},
        bx_vals::Vector{T}, dbx_vals::Vector{T},
        by_vals::Vector{T}, dby_vals::Vector{T},
        bz_vals::Vector{T}, dbz_vals::Vector{T},
        xbasis, ybasis, zbasis, poisson::PO, w::Vector{T},
        c1h::T, c2h::T, h2::T, a2_11::T, a2_12::T, a2_21::T,
        a2_22::T) where {T <: AbstractFloat, PO}
    np = length(X)
    return function (res::Vector{T}, δ::Vector{T}, ::Any)
        @inbounds for p in 1:np
            X1[p] = X[p] + δ[p]
            Y1[p] = Y[p] + δ[np + p]
            Z1[p] = Z[p] + δ[2 * np + p]
            X2[p] = X[p] + δ[3 * np + p]
            Y2[p] = Y[p] + δ[4 * np + p]
            Z2[p] = Z[p] + δ[5 * np + p]
        end
        _low3d_deposit_and_poisson!(
            Phi1, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X1, Y1, Z1, w; compute_residual = false)
        _low3d_deposit_and_poisson!(
            Phi2, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X2, Y2, Z2, w; compute_residual = false)
        @inbounds for p in 1:np
            fx1, fy1, fz1 = _low3d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, Phi1, X1[p], Y1[p], Z1[p])
            fx2, fy2, fz2 = _low3d_eval_grad_point!(
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, Phi2, X2[p], Y2[p], Z2[p])
            vx = Vx[p]
            vy = Vy[p]
            vz = Vz[p]
            res[p] = δ[p] - (c1h * vx + h2 * (a2_11 * fx1 + a2_12 * fx2))
            res[np + p] = δ[np + p] - (c1h * vy + h2 * (a2_11 * fy1 + a2_12 * fy2))
            res[2 * np + p] = δ[2 * np + p] - (c1h * vz + h2 * (a2_11 * fz1 + a2_12 * fz2))
            res[3 * np + p] = δ[3 * np + p] - (c2h * vx + h2 * (a2_21 * fx1 + a2_22 * fx2))
            res[4 * np + p] = δ[4 * np + p] - (c2h * vy + h2 * (a2_21 * fy1 + a2_22 * fy2))
            res[5 * np + p] = δ[5 * np + p] - (c2h * vz + h2 * (a2_21 * fz1 + a2_22 * fz2))
        end
        return res
    end
end

"""
    integrate(problem::LowVlasov3DProblem,
              method::SpaceTimeGalerkin{<:LowFlowMap3DAnsatz, <:LowVariationalCoupling})

Integrate a 3D3V (`t + x + y + z + vₓ + v_y + v_z`) [`LowVlasov3DProblem`](@ref) with a
[`LowFlowMap3DAnsatz`](@ref) and [`LowVariationalCoupling`](@ref) using the exact 3D periodic
Poisson solver (`SimpleSplines.SpectralOperator` on uniform `Float32`/`Float64` meshes, Kronecker
eigenbasis otherwise) and the selected variational time scheme (`:midpoint`, `:energy_conserving`,
or `:gauss4`).

Returns a named tuple `(; times, electric_energy, kinetic_energy, total_energy, momentum_x,
momentum_y, momentum_z, gauss_residual, positions_x, positions_y, positions_z, velocities_x,
velocities_y, velocities_z, weights, phi_coeffs, max_iterations, converged)`:

- `times`: timestamps of the recorded steps from `timespan(problem)[1]` in steps of
  `timestep(problem)` (controlled by `diagnostics_every`; empty when `0`). When `diagnostics_every
  ≥ 1`, the last is the last whole step, which reaches `timespan(problem)[2]` only when
  `timestep(problem)` divides the span.
- `electric_energy`: electrostatic field energy `½ ∫ |∇ϕ|² dx dy dz` at each recorded step.
- `kinetic_energy`: characteristic kinetic energy `½ ∑ w_p (Vx_p² + Vy_p² + Vz_p²)` at each
  recorded step.
- `total_energy`: `kinetic_energy .+ electric_energy` at each recorded step.
- `momentum_x`, `momentum_y`, `momentum_z`: total characteristic momenta `∑ w_p Vx_p`,
  `∑ w_p Vy_p`, and `∑ w_p Vz_p` at each recorded step.
- `gauss_residual`: maximum discrete Gauss law residual
  `‖(K_x ⊗ M_y ⊗ M_z + M_x ⊗ K_y ⊗ M_z + M_x ⊗ M_y ⊗ K_z) Φ - (b_1 - ρ)‖_∞` at each recorded step.
- `positions_x`, `positions_y`, `positions_z`, `velocities_x`, `velocities_y`, `velocities_z`,
  `weights`: final characteristic positions (wrapped into `xspan`), velocities, and non-negative
  normalised Liouville weights.
- `phi_coeffs`: final tensor B-spline coefficient array `Φ` of the zero-mean triply periodic base
  potential `ϕ`.
- `max_iterations`: maximum fixed-point iteration count reached across all steps.
- `converged`: `true` if every step satisfied the fixed-point tolerance within `max_iterations`.
"""
function integrate(problem::LowVlasov3DProblem,
        method::SpaceTimeGalerkin{<:LowFlowMap3DAnsatz, <:LowVariationalCoupling})
    a = ansatz(method)
    _check_low_3d_compatibility(problem, a)
    return _integrate_low_3d(problem, a, coupling(method))
end

function _integrate_low_3d(problem::LowVlasov3DProblem{T}, a::LowFlowMap3DAnsatz{T},
        c::LowVariationalCoupling{TT, M}) where {T <: AbstractFloat, TT, M}
    t0, t1 = timespan(problem)
    h = timestep(problem)
    nsteps = ntimesteps(t0, t1, h)
    nsteps ≥ 1 || throw(ArgumentError(
        "timespan ($t0, $t1) and timestep $h yield fewer than 1 step ($nsteps)"))

    tol = c.tol === nothing ? T(100) * eps(T) : convert(T, c.tol)
    (isfinite(tol) && tol > zero(T)) || throw(ArgumentError(
        "tol = $(c.tol) is $tol in $T; it must be finite and positive there"))
    max_iters = c.max_iterations
    scheme = c.scheme
    diag_ev = c.diagnostics_every

    poisson = _build_low3d_poisson(a)
    return _integrate_low_3d_run!(
        problem, a, poisson, t0, h, nsteps, tol, max_iters, scheme, diag_ev, Val(M))
end

function _integrate_low_3d_run!(problem::LowVlasov3DProblem{T}, a::LowFlowMap3DAnsatz{T},
        poisson::PO, t0::T, h::T, nsteps::Int, tol::T, max_iters::Int,
        scheme::Symbol, diag_ev::Int, ::Val{M}) where {T <: AbstractFloat, PO, M}
    xbasis = a.xbasis
    ybasis = a.ybasis
    zbasis = a.zbasis
    nx = nbasis(xbasis)
    ny = nbasis(ybasis)
    nz = nbasis(zbasis)
    (xa, xb), (ya, yb), (za, zb) = xspan(problem)
    Lx = xb - xa
    Ly = yb - ya
    Lz = zb - za
    X, Y, Z, Vx, Vy, Vz, w = _seed_low_3d_particles(problem, a)

    nrec = diag_ev == 0 ? 0 : 1 + (nsteps ÷ diag_ev) + (nsteps % diag_ev == 0 ? 0 : 1)
    times = Vector{T}(undef, nrec)
    electric_energy = Vector{T}(undef, nrec)
    kinetic_energy = Vector{T}(undef, nrec)
    total_energy = Vector{T}(undef, nrec)
    momentum_x = Vector{T}(undef, nrec)
    momentum_y = Vector{T}(undef, nrec)
    momentum_z = Vector{T}(undef, nrec)
    gauss_residual = Vector{T}(undef, nrec)

    Phi = zeros(T, nx, ny, nz)
    R = zeros(T, nx, ny, nz)
    bx_vals = zeros(T, degree(xbasis) + 1)
    dbx_vals = zeros(T, degree(xbasis) + 1)
    by_vals = zeros(T, degree(ybasis) + 1)
    dby_vals = zeros(T, degree(ybasis) + 1)
    bz_vals = zeros(T, degree(zbasis) + 1)
    dbz_vals = zeros(T, degree(zbasis) + 1)

    rec_idx = 0
    if diag_ev > 0
        rec_idx = 1
        times[1] = t0
        ep0, g0 = _low3d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X, Y, Z, w; compute_residual = true)
        ek0, px0, py0, pz0 = _low3d_kinetic_and_momentum(w, Vx, Vy, Vz)
        electric_energy[1] = ep0
        kinetic_energy[1] = ek0
        total_energy[1] = ek0 + ep0
        momentum_x[1] = px0
        momentum_y[1] = py0
        momentum_z[1] = pz0
        gauss_residual[1] = g0
    elseif scheme === :energy_conserving
        _low3d_deposit_and_poisson!(
            Phi, R, bx_vals, by_vals, bz_vals, xbasis, ybasis, zbasis, poisson,
            X, Y, Z, w; compute_residual = false)
    end

    max_it_used = 0
    all_converged = true

    if scheme === :midpoint
        Xb = similar(X)
        Yb = similar(Y)
        Zb = similar(Z)
        Fx = similar(X)
        Fy = similar(Y)
        Fz = similar(Z)
        if M == 0
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                ep, ek, px, py, pz, step_g, iters, step_conv = _low3d_step_midpoint!(
                    X, Y, Z, Vx, Vy, Vz, Xb, Yb, Zb, Fx, Fy, Fz, Phi, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                    xbasis, ybasis, zbasis, poisson, w, xa, Lx, ya, Ly, za, Lz,
                    h, tol, max_iters, record_step, need_final_phi)
                if iters > max_it_used
                    max_it_used = iters
                end
                all_converged &= step_conv
                if record_step
                    rec_idx += 1
                    times[rec_idx] = t0 + convert(T, step) * h
                    electric_energy[rec_idx] = ep
                    kinetic_energy[rec_idx] = ek
                    total_energy[rec_idx] = ek + ep
                    momentum_x[rec_idx] = px
                    momentum_y[rec_idx] = py
                    momentum_z[rec_idx] = pz
                    gauss_residual[rec_idx] = step_g
                end
            end
        else
            half_h = T(0.5) * h
            quarter_h2 = T(0.25) * h * h
            np = length(X)
            δ = Vector{T}(undef, 3 * np)
            F! = _make_low3d_midpoint_residual!(
                X, Y, Z, Vx, Vy, Vz, Xb, Yb, Zb, Phi, R,
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, poisson, w, half_h, quarter_h2)
            nlprob = GeometricSolvers.NonlinearProblem(F!, _low_anderson_noop_jacobian!)
            opts = _low_anderson_options(T, tol, max_iters)
            solver = GeometricSolvers.init(
                nlprob, δ, GeometricSolvers.Anderson(Val(M)); options = opts)
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                for p in 1:np
                    δ[p] = half_h * Vx[p]
                    δ[np + p] = half_h * Vy[p]
                    δ[2 * np + p] = half_h * Vz[p]
                end
                δ_sol, st = GeometricSolvers.solve!(solver, δ)
                iters = Int(st.iterations)
                step_conv = st.code == GeometricSolvers.SUCCESS
                for p in 1:np
                    Xb[p] = X[p] + δ_sol[p]
                    Yb[p] = Y[p] + δ_sol[np + p]
                    Zb[p] = Z[p] + δ_sol[2 * np + p]
                end
                ep, ek, px, py, pz, step_g, iters, step_conv = _low3d_midpoint_finish!(
                    X, Y, Z, Vx, Vy, Vz, Xb, Yb, Zb, Phi, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                    xbasis, ybasis, zbasis, poisson, w, xa, Lx, ya, Ly, za, Lz, h, half_h,
                    iters, step_conv, record_step, need_final_phi)
                if iters > max_it_used
                    max_it_used = iters
                end
                all_converged &= step_conv
                if record_step
                    rec_idx += 1
                    times[rec_idx] = t0 + convert(T, step) * h
                    electric_energy[rec_idx] = ep
                    kinetic_energy[rec_idx] = ek
                    total_energy[rec_idx] = ek + ep
                    momentum_x[rec_idx] = px
                    momentum_y[rec_idx] = py
                    momentum_z[rec_idx] = pz
                    gauss_residual[rec_idx] = step_g
                end
            end
        end
    elseif scheme === :energy_conserving
        X1 = similar(X)
        Y1 = similar(Y)
        Z1 = similar(Z)
        Fx = similar(X)
        Fy = similar(Y)
        Fz = similar(Z)
        Phi1 = zeros(T, nx, ny, nz)
        Phi_avg = zeros(T, nx, ny, nz)
        breaks_x = Vector{T}(breakpoints(mesh(xbasis)))
        breaks_y = Vector{T}(breakpoints(mesh(ybasis)))
        breaks_z = Vector{T}(breakpoints(mesh(zbasis)))
        nq_seg = fld(degree(xbasis) + degree(ybasis) + degree(zbasis), 2) + 1
        ref_quad = SplineQuadrature(
            BSplineBasis(UniformMesh(1, -one(T) .. one(T)), 1, Free()); nq = nq_seg)
        gl_xi = Vector{T}(quadrature_nodes(ref_quad))
        gl_w = Vector{T}(quadrature_weights(ref_quad))
        if M == 0
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                ep, ek, px, py, pz, step_g, iters,
                step_conv = _low3d_step_energy_conserving!(
                    X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, Fx, Fy, Fz, Phi, Phi1, Phi_avg, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                    xbasis, ybasis, zbasis, breaks_x, breaks_y, breaks_z, gl_xi, gl_w,
                    poisson, w, xa, xb, Lx, ya, yb, Ly, za, zb, Lz, h, tol, max_iters,
                    record_step)
                if iters > max_it_used
                    max_it_used = iters
                end
                all_converged &= step_conv
                if record_step
                    rec_idx += 1
                    times[rec_idx] = t0 + convert(T, step) * h
                    electric_energy[rec_idx] = ep
                    kinetic_energy[rec_idx] = ek
                    total_energy[rec_idx] = ek + ep
                    momentum_x[rec_idx] = px
                    momentum_y[rec_idx] = py
                    momentum_z[rec_idx] = pz
                    gauss_residual[rec_idx] = step_g
                end
            end
        else
            half_h2 = T(0.5) * h * h
            np = length(X)
            δ = Vector{T}(undef, 3 * np)
            F! = _make_low3d_ec_residual!(
                X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, Phi, Phi1, Phi_avg, R,
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, breaks_x, breaks_y, breaks_z, gl_xi, gl_w,
                poisson, w, xa, xb, Lx, ya, yb, Ly, za, zb, Lz, h, half_h2)
            nlprob = GeometricSolvers.NonlinearProblem(F!, _low_anderson_noop_jacobian!)
            opts = _low_anderson_options(T, tol, max_iters)
            solver = GeometricSolvers.init(
                nlprob, δ, GeometricSolvers.Anderson(Val(M)); options = opts)
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                for p in 1:np
                    fx0, fy0, fz0 = _low3d_eval_grad_point!(
                        bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                        xbasis, ybasis, zbasis, Phi, X[p], Y[p], Z[p])
                    δ[p] = h * Vx[p] + half_h2 * fx0
                    δ[np + p] = h * Vy[p] + half_h2 * fy0
                    δ[2 * np + p] = h * Vz[p] + half_h2 * fz0
                end
                δ_sol, st = GeometricSolvers.solve!(solver, δ)
                iters = Int(st.iterations)
                step_conv = st.code == GeometricSolvers.SUCCESS
                for p in 1:np
                    X1[p] = X[p] + δ_sol[p]
                    Y1[p] = Y[p] + δ_sol[np + p]
                    Z1[p] = Z[p] + δ_sol[2 * np + p]
                end
                ep, ek, px, py, pz, step_g,
                iters, step_conv = _low3d_energy_conserving_finish!(
                    X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, Phi, Phi1, Phi_avg, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                    xbasis, ybasis, zbasis, breaks_x, breaks_y, breaks_z, gl_xi, gl_w,
                    poisson, w, xa, xb, Lx, ya, yb, Ly, za, zb, Lz, h,
                    iters, step_conv, record_step)
                if iters > max_it_used
                    max_it_used = iters
                end
                all_converged &= step_conv
                if record_step
                    rec_idx += 1
                    times[rec_idx] = t0 + convert(T, step) * h
                    electric_energy[rec_idx] = ep
                    kinetic_energy[rec_idx] = ek
                    total_energy[rec_idx] = ek + ep
                    momentum_x[rec_idx] = px
                    momentum_y[rec_idx] = py
                    momentum_z[rec_idx] = pz
                    gauss_residual[rec_idx] = step_g
                end
            end
        end
    else
        X1 = similar(X)
        Y1 = similar(Y)
        Z1 = similar(Z)
        X2 = similar(X)
        Y2 = similar(Y)
        Z2 = similar(Z)
        Fx1 = similar(X)
        Fy1 = similar(Y)
        Fz1 = similar(Z)
        Fx2 = similar(X)
        Fy2 = similar(Y)
        Fz2 = similar(Z)
        Phi1 = zeros(T, nx, ny, nz)
        Phi2 = zeros(T, nx, ny, nz)
        if M == 0
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                ep, ek, px, py, pz, step_g, iters, step_conv = _low3d_step_gauss4!(
                    X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, X2, Y2, Z2,
                    Fx1, Fy1, Fz1, Fx2, Fy2, Fz2, Phi, Phi1, Phi2, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                    xbasis, ybasis, zbasis, poisson, w, xa, Lx, ya, Ly, za, Lz,
                    h, tol, max_iters, record_step, need_final_phi)
                if iters > max_it_used
                    max_it_used = iters
                end
                all_converged &= step_conv
                if record_step
                    rec_idx += 1
                    times[rec_idx] = t0 + convert(T, step) * h
                    electric_energy[rec_idx] = ep
                    kinetic_energy[rec_idx] = ek
                    total_energy[rec_idx] = ek + ep
                    momentum_x[rec_idx] = px
                    momentum_y[rec_idx] = py
                    momentum_z[rec_idx] = pz
                    gauss_residual[rec_idx] = step_g
                end
            end
        else
            s3 = sqrt(T(3))
            c1h = (T(0.5) - s3 / T(6)) * h
            c2h = (T(0.5) + s3 / T(6)) * h
            a2_11 = one(T) / T(24)
            a2_12 = one(T) / T(8) - s3 / T(12)
            a2_21 = one(T) / T(8) + s3 / T(12)
            a2_22 = a2_11
            ba1 = T(0.25) + s3 / T(12)
            ba2 = T(0.25) - s3 / T(12)
            h2 = h * h
            half_h = T(0.5) * h
            np = length(X)
            δ = Vector{T}(undef, 6 * np)
            F! = _make_low3d_gauss4_residual!(
                X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, X2, Y2, Z2, Phi1, Phi2, R,
                bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                xbasis, ybasis, zbasis, poisson, w,
                c1h, c2h, h2, a2_11, a2_12, a2_21, a2_22)
            nlprob = GeometricSolvers.NonlinearProblem(F!, _low_anderson_noop_jacobian!)
            opts = _low_anderson_options(T, tol, max_iters)
            solver = GeometricSolvers.init(
                nlprob, δ, GeometricSolvers.Anderson(Val(M)); options = opts)
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                for p in 1:np
                    vx = Vx[p]
                    vy = Vy[p]
                    vz = Vz[p]
                    δ[p] = c1h * vx
                    δ[np + p] = c1h * vy
                    δ[2 * np + p] = c1h * vz
                    δ[3 * np + p] = c2h * vx
                    δ[4 * np + p] = c2h * vy
                    δ[5 * np + p] = c2h * vz
                end
                δ_sol, st = GeometricSolvers.solve!(solver, δ)
                iters = Int(st.iterations)
                step_conv = st.code == GeometricSolvers.SUCCESS
                for p in 1:np
                    X1[p] = X[p] + δ_sol[p]
                    Y1[p] = Y[p] + δ_sol[np + p]
                    Z1[p] = Z[p] + δ_sol[2 * np + p]
                    X2[p] = X[p] + δ_sol[3 * np + p]
                    Y2[p] = Y[p] + δ_sol[4 * np + p]
                    Z2[p] = Z[p] + δ_sol[5 * np + p]
                end
                ep, ek, px, py, pz, step_g, iters, step_conv = _low3d_gauss4_finish!(
                    X, Y, Z, Vx, Vy, Vz, X1, Y1, Z1, X2, Y2, Z2, Phi, Phi1, Phi2, R,
                    bx_vals, dbx_vals, by_vals, dby_vals, bz_vals, dbz_vals,
                    xbasis, ybasis, zbasis, poisson, w, xa, Lx, ya, Ly, za, Lz,
                    h, h2, half_h, ba1, ba2, iters, step_conv, record_step, need_final_phi)
                if iters > max_it_used
                    max_it_used = iters
                end
                all_converged &= step_conv
                if record_step
                    rec_idx += 1
                    times[rec_idx] = t0 + convert(T, step) * h
                    electric_energy[rec_idx] = ep
                    kinetic_energy[rec_idx] = ek
                    total_energy[rec_idx] = ek + ep
                    momentum_x[rec_idx] = px
                    momentum_y[rec_idx] = py
                    momentum_z[rec_idx] = pz
                    gauss_residual[rec_idx] = step_g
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
        momentum_z,
        gauss_residual,
        positions_x = X,
        positions_y = Y,
        positions_z = Z,
        velocities_x = Vx,
        velocities_y = Vy,
        velocities_z = Vz,
        weights = w,
        phi_coeffs = Phi,
        max_iterations = max_it_used,
        converged = all_converged)
end
