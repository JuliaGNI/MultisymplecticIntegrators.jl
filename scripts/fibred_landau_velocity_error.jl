# The velocity error of the fibred slab on Maxwellian Landau damping, which sets the bounds of the
# Landau testset of `test/problems/fibred_parity_vlasov.jl`.
#
#   julia --startup-file=no --project=. scripts/fibred_landau_velocity_error.jl
#
# The reference, `test/helpers/linearised_vp_reference.jl`, steps with the implicit midpoint rule
# at the test's dt = 0.05, as the slab does, so the relative 2-norm error of the electric energy
# holds no temporal part. The script prints the reference's own error (finer Nv, larger Vmax), the
# temporal error that a Störmer–Verlet reference adds at the same dt, the spatial part at the
# test's 12 cells in x, and the error at each graded and uniform velocity mesh and each Krylov
# rank. It writes nothing.

using LinearAlgebra: BLAS, norm
using MultisymplecticIntegrators

include(joinpath(@__DIR__, "..", "test", "helpers", "linearised_vp_reference.jl"))

BLAS.set_num_threads(1)

function stoermer_verlet_epot(k, alpha, T, dt; Nv = 512, Vmax = 8.0)
    dv = Vmax / Nv
    v = [(j - 0.5) * dv for j in 1:Nv]
    w = exp.(-0.5 .* v .^ 2) ./ sqrt(2.0 * Float64(pi))
    L = 2.0 * Float64(pi) / k
    phi(Q) = -(2.0 * dv / k^2) * sum(w .* Q)
    P = zeros(Nv)
    Q = fill(-alpha, Nv)
    E = [0.25 * L * k^2 * phi(Q)^2]
    for _ in 1:round(Int, T / dt)
        Q .-= (0.5 * dt) .* k^2 .* v .^ 2 .* P
        P .+= dt .* (Q .- phi(Q))
        Q .-= (0.5 * dt) .* k^2 .* v .^ 2 .* P
        push!(E, 0.25 * L * k^2 * phi(Q)^2)
    end
    return E
end

const K, ALPHA, VMAX, DT, TEND = 0.5, 0.05, 6.0, 0.05, 15.0
const PROB = LinearisedParityVlasov.maxwellian(;
    k = K, alpha = ALPHA, vmax = VMAX, timespan = (0.0, TEND), timestep = DT)
const REF = reference_linearised_vp(:maxwellian, K, ALPHA, TEND, DT; Nv = 512, Vmax = 8.0).E_pot

relerr(E, Eref = REF) = norm(E .- Eref) / norm(Eref)
fmt(x) = string(round(x; sigdigits = 3))
energy(a) = integrate(PROB, SpaceTimeGalerkin(a)).electric_energy
function graded(Mv; nx = 12, r = nothing)
    FibredSpaceTimeAnsatz(;
        degree = (3, 3), ncells = (nx, Mv), xspan = xspan(PROB),
        vmesh = resonant_velocity_mesh(Mv, VMAX; v_res = 2.83), velocity_rank = r)
end
function uniform(Mv)
    FibredSpaceTimeAnsatz(;
        degree = (3, 3), ncells = (12, Mv), xspan = xspan(PROB), vspan = vspan(PROB))
end

println("Julia ", VERSION, ", ", Sys.MACHINE, ", check_bounds = ",
    Base.JLOptions().check_bounds, ", BLAS threads = ", BLAS.get_num_threads())
println("reference, Nv = 512 against 1024: ",
    fmt(relerr(REF, reference_linearised_vp(:maxwellian, K, ALPHA, TEND, DT; Nv = 1024).E_pot)))
println("reference, Vmax = 8 against 10:   ",
    fmt(relerr(REF,
        reference_linearised_vp(:maxwellian, K, ALPHA, TEND, DT; Nv = 640, Vmax = 10.0).E_pot)))
println("Störmer–Verlet against implicit midpoint, same dt: ",
    fmt(relerr(stoermer_verlet_epot(K, ALPHA, TEND, DT))))
E48 = energy(graded(32; nx = 48))
println("spatial part, graded Mv = 32, 12 against 48 cells in x: ",
    fmt(relerr(energy(graded(32)), E48)))
for Mv in (8, 12, 16, 20, 24, 32)
    println("graded  Mv = ", lpad(Mv, 2), ": ", fmt(relerr(energy(graded(Mv)))))
end
for Mv in (8, 24)
    println("uniform Mv = ", lpad(Mv, 2), ": ", fmt(relerr(energy(uniform(Mv)))))
end
for r in (6, 10, 12, 14, 16)
    println("graded  Mv = 24, rank ", lpad(r, 2), ": ", fmt(relerr(energy(graded(24; r)))))
end
