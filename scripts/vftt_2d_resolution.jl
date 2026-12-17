# The field error of the `VariationalFTTAnsatz` case `sep-2d-vftt-smoke` of
# `scripts/nonvlasov_benchmark.jl`, split into the error of its tensor rule, the error of its time
# integration and the error of its reduced model, at `nq` nodes per axis:
#
#     julia --startup-file=no --project=scripts scripts/vftt_2d_resolution.jl [nq …]
#
# (default `24 48 96`). The problem, the state and the velocity are those of the case: the 2D φ⁴
# field with `c = 0.5`, `m = 0.5`, `β = 1` on the unit periodic square, `h = 0.015` to `t = 0.3`,
# and two ranks of widths 0.15 to 0.17, Gaussians of standard deviation `w / (π √2) ≈ 0.036` in `x`.
# For each `nq` the script prints:
#
# - `E(nq)` and `E(256)`, the energy of the initial state on the tensor rule of `nq` and of 256
#   nodes per axis. The rule is the trapezoidal rule of a smooth periodic integrand, so `E(256)`
#   stands for the energy of the field; the difference is the error of the rule;
# - `VFTT`, the relative L² difference at `t = 0.3` between the field of `integrate` and the
#   spectral Yoshida-4 reference `yoshida4_periodic_2d` of 64 modes and `dt = 0.0025` on its
#   nodes, started from the same field and velocity;
# - `RK4`, the same difference for `rk4_manifold_integrate` of the same reduced Lagrangian,
#   `vftt_lagrangian` at `nq`, with `dt = 0.005`: a second integrator of the reduced model;
# - `VFTT–RK4`, the relative L² difference between the two integrations of the reduced model,
#   the time error of the midpoint rule at `h = 0.015`;
# - `‖u‖`, the root mean square of the field on the reference's nodes at `t = 0.3`, for the run,
#   and for the reference at `t = 0` and `t = 0.3`.
#
# Last, it prints the reference's own error: its relative L² difference from the reference of 96
# modes and `dt = 0.00125` on the common nodes.

using ForwardDiff
using LinearAlgebra
using MultisymplecticIntegrators
using Printf

include(joinpath(@__DIR__, "spectral_oracles.jl"))
include(joinpath(@__DIR__, "physics_diagnostics.jl"))

const MSI = MultisymplecticIntegrators
const Q0 = [0.6, 0.25, 0.45, 0.16, 0.16, 0.5, 0.75, 0.55, 0.17, 0.15]
const Q̇0 = [0.0, 0.70, 0.15, 0.0, 0.0, 0.0, -0.70, -0.15, 0.0, 0.0]
const T_END = 0.3

function problem()
    SeparableLagrangianPDEProblem(; xspan = ((0.0, 1.0), (0.0, 1.0)),
        timespan = (0.0, T_END), timestep = 0.015, c = 0.5, m = 0.5, β = 1.0)
end

field(p, ansatz, q, x) = [MSI.vftt_field(p, ansatz, q, (xi, yj)) for xi in x, yj in x]

function reference(p, ansatz, N, dt)
    x, _, _ = periodic_fourier_grid(N, (0.0, 1.0))
    u0 = field(p, ansatz, Q0, x)
    v0 = [ForwardDiff.derivative(τ -> MSI.vftt_field(p, ansatz, Q0 .+ τ .* Q̇0, (xi, yj)), 0.0)
          for xi in x, yj in x]
    return yoshida4_periodic_2d(u0, v0, (0.0, 1.0), (0.0, 1.0), (0.0, T_END), dt;
        c = p.c, m = p.m, β = p.β)
end

rel(a, b) = norm(a .- b) / norm(b)
rms(a) = norm(a) / sqrt(length(a))

function main(args)
    nqs = isempty(args) ? [24, 48, 96] : parse.(Int, args)
    p = problem()
    ref = reference(p, VariationalFTTAnsatz(Q0, Q̇0; nq = 2), 64, 0.0025)
    ref_fine = reference(p, VariationalFTTAnsatz(Q0, Q̇0; nq = 2), 96, 0.00125)
    U_ref = ref.u[end]
    E_field = last(MSI.vftt_lagrangian(p, VariationalFTTAnsatz(Q0, Q̇0; nq = 256), Q0, Q̇0))
    println("Julia ", VERSION, ", MultisymplecticIntegrators ", pkgversion(MSI))
    for nq in nqs
        ansatz = VariationalFTTAnsatz(Q0, Q̇0; nq, inertia = 1e-4)
        E_nq = last(MSI.vftt_lagrangian(p, ansatz, Q0, Q̇0))
        run = integrate(p, ansatz)
        lagrangian(q, q̇) = first(MSI.vftt_lagrangian(p, ansatz, q, q̇))
        rk4 = rk4_manifold_integrate(lagrangian, Q0, Q̇0, (0.0, T_END), 0.005)
        U_run = field(p, ansatz, run.q[:, end], ref.x)
        U_rk4 = field(p, ansatz, rk4.q[end], ref.x)
        @printf("nq = %3d  converged %s  E(nq) %.6f  E(256) %.6f  VFTT %.3e  RK4 %.3e  VFTT–RK4 %.2e  ‖u‖ %.4f (reference %.4f → %.4f)\n",
            nq, all(run.converged), E_nq, E_field, rel(U_run, U_ref), rel(U_rk4, U_ref),
            rel(U_run, U_rk4), rms(U_run), rms(ref.u[1]), rms(U_ref))
    end
    @printf("reference: 64 modes against 96 modes on the common nodes %.2e\n",
        rel(U_ref[1:2:end, 1:2:end], ref_fine.u[end][1:3:end, 1:3:end]))
    return 0
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && exit(main(ARGS))
