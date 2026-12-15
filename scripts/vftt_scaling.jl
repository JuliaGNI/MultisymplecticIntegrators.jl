# The wall time of the variational functional tensor train at `d = 2` and `d = 6`.
#
#   julia --startup-file=no --project=. scripts/vftt_scaling.jl
#
# Integrates the scaling case of `test/ansatz/variational_ftt.jl` in `Float64`: the box `[0, 1]^d`,
# 15 steps of `0.015`, `c = 0.3`, `m = 0.5`, `β = 0.5`, two ranks at `nq = 32` and `inertia = 1e-4`.
# After one warm-up run at each `d`, it takes the minimum of 3 timed runs, prints the machine's
# `uptime`, the Julia version, both times and their ratio, and exits non-zero when the time at
# `d = 6` is not below `40×` that at `d = 2`. The test file asserts the allocation ratio; no test
# asserts a wall time.
#
# The source of the bound is the cost model of a step. One evaluation of the Lagrangian costs
# `O(d R² nq + d³ R² + d R⁴ nq)` (the docstring of `VariationalFTTAnsatz`): 1312 at `d = 2` and
# 4704 at `d = 6` for `R = 2` and `nq = 32`, a factor 3.6. The Newton solve differentiates it in
# forward mode over the `n = R(1 + 2d)` unknowns, 10 and 26: the gradient in `n` directions, a
# further factor 2.6, and the Jacobian in `n²`, a further factor 6.8. The expected ratio is so
# about 9 where the gradients dominate and about 24 where the Jacobians do; the bound `40` is that
# 24 with a margin of 1.6 for the load of the machine.

using MultisymplecticIntegrators
using Printf

# The start of the scaling runs: rank 1 at amplitude 0.7, centres 0.30, widths 0.35 and centre
# velocities 0.20; rank 2 at 0.5, 0.70, 0.36 and -0.15; every other velocity zero.
function scaling_state(d)
    bs = 1 + 2d
    q = zeros(2bs)
    q̇ = zeros(2bs)
    q[1] = 0.7
    q[2:(1 + d)] .= 0.30
    q[(2 + d):bs] .= 0.35
    q̇[2:(1 + d)] .= 0.20
    q[bs + 1] = 0.5
    q[(bs + 2):(bs + 1 + d)] .= 0.70
    q[(bs + 2 + d):(2bs)] .= 0.36
    q̇[(bs + 2):(bs + 1 + d)] .= -0.15
    return q, q̇
end

function scaling_time(d)
    problem = SeparableLagrangianPDEProblem(; xspan = ntuple(_ -> (0.0, 1.0), d),
        timespan = (0.0, 0.225), timestep = 0.015, c = 0.3, m = 0.5, β = 0.5)
    ansatz = VariationalFTTAnsatz(scaling_state(d)...; nq = 32, inertia = 1e-4)
    integrate(problem, ansatz)
    return minimum(_ -> (@elapsed integrate(problem, ansatz)), 1:3)
end

function main()
    uptime = strip(read(`uptime`, String))
    t2 = scaling_time(2)
    t6 = scaling_time(6)
    ratio = t6 / t2
    @printf("uptime: %s\nJulia %s\nd = 2: %.4f s\nd = 6: %.4f s\nratio: %.2f (bound 40)\n",
        uptime, VERSION, t2, t6, ratio)
    return ratio < 40 ? 0 : 1
end

exit(main())
