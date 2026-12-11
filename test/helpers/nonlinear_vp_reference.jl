# Independent Fourier–Fourier Strang splitting reference for 1D1V nonlinear Vlasov–Poisson
# on [0, L] × [-Vmax, Vmax]. Uses DFT matrices so the reference is 100% independent of
# `SimpleSplines` and Low's Lagrangian flow-map discretisation.
function _dft_matrix(N::Int)
    twopi = 2.0 * Float64(pi)
    F = Matrix{ComplexF64}(undef, N, N)
    for k in 0:(N - 1), j in 0:(N - 1)

        F[k + 1, j + 1] = exp(-im * twopi * k * j / N)
    end
    return F
end

function reference_nonlinear_vp(f0_fn, L::Float64, Vmax::Float64, T::Float64, dt::Float64;
        Nx::Int = 32, Nv::Int = 64)
    twopi = 2.0 * Float64(pi)
    dx = L / Nx
    dv = 2.0 * Vmax / Nv
    xs = [j * dx for j in 0:(Nx - 1)]
    vs = [-Vmax + j * dv for j in 0:(Nv - 1)]
    kx = [j <= Nx ÷ 2 ? j * twopi / L : (j - Nx) * twopi / L for j in 0:(Nx - 1)]
    kv = [j <= Nv ÷ 2 ? j * twopi / (2.0 * Vmax) : (j - Nv) * twopi / (2.0 * Vmax)
          for j in 0:(Nv - 1)]

    Fx = _dft_matrix(Nx)
    IFx = adjoint(Fx) ./ Nx
    Fv = _dft_matrix(Nv)
    IFv = adjoint(Fv) ./ Nv

    f = [f0_fn(x, v) for x in xs, v in vs]
    phase_x_half = [exp(-im * kx[a] * vs[j] * (0.5 * dt)) for a in 1:Nx, j in 1:Nv]

    function field_and_energy(fmat::Matrix{Float64})
        rho = vec(sum(fmat; dims = 2)) .* dv
        rho_hat = Fx * (rho .- 1.0)
        E_hat = zeros(ComplexF64, Nx)
        for a in 2:Nx
            if abs(kx[a]) > 1e-12
                E_hat[a] = im * rho_hat[a] / kx[a]
            end
        end
        E = real.(IFx * E_hat)
        epot = 0.5 * dx * sum(abs2, E)
        return E, epot
    end

    nsteps = round(Int, T / dt)
    ts = collect(0:nsteps) .* dt
    E_pot = Vector{Float64}(undef, nsteps + 1)
    _, E_pot[1] = field_and_energy(f)

    for step in 1:nsteps
        f = real.(IFx * ((Fx * f) .* phase_x_half))
        E, _ = field_and_energy(f)
        phase_v = [exp(im * kv[j] * E[i] * dt) for i in 1:Nx, j in 1:Nv]
        f = real.(((f * transpose(Fv)) .* phase_v) * transpose(IFv))
        f = real.(IFx * ((Fx * f) .* phase_x_half))
        _, E_pot[step + 1] = field_and_energy(f)
    end
    return (; ts, E_pot)
end
