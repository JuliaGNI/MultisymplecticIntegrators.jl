using LinearAlgebra: Diagonal, I, dot, lu

# Independent high-resolution discrete-velocity reference for single-mode k linearised
# Vlasov–Poisson in (P, Q) on v ∈ [0, Vmax]: P' = Q - Φ(Q), Q' = -k²v² P, Φ(Q) = c ⋅ Q.
# It steps with the implicit midpoint rule, which is the time discretisation of the midpoint
# slab on this linear system, so a comparison at the same dt carries no temporal error. Its own
# error on the Landau run of `test/problems/fibred_parity_vlasov.jl` is below 2e-14 in the
# relative 2-norm of E_pot (Nv = 512 against 1024, and Vmax = 8 against 10).
function reference_linearised_vp(kind::Symbol, k::Float64, alpha::Float64, T::Float64,
        dt::Float64; Nv::Int = 512, Vmax::Float64 = 8.0)
    dv = Vmax / Nv
    v = [(j - 0.5) * dv for j in 1:Nv]
    fM = exp.(-0.5 .* v .^ 2) ./ sqrt(2.0 * Float64(pi))
    w = kind === :maxwellian ? fM : (v .^ 2 .- 2.0) .* fM
    L = 2.0 * Float64(pi) / k
    c = -(2.0 * dv / k^2) .* w
    A = [zeros(Nv, Nv) (I - ones(Nv) * c'); -Diagonal(k^2 .* v .^ 2) zeros(Nv, Nv)]
    F = lu(I - (0.5 * dt) .* A)
    B = I + (0.5 * dt) .* A
    y = [zeros(Nv); fill(-alpha, Nv)]
    epot(y) = 0.25 * L * k^2 * dot(c, view(y, (Nv + 1):(2Nv)))^2
    nsteps = round(Int, T / dt)
    ts = collect(0:nsteps) .* dt
    E_pot = Vector{Float64}(undef, nsteps + 1)
    E_pot[1] = epot(y)
    for step in 1:nsteps
        y = F \ (B * y)
        E_pot[step + 1] = epot(y)
    end
    return (; ts, E_pot)
end
