# The shared setup of the fixed-boundary test files, `test/ansatz/network.jl` and
# `test/couplings/fixed_boundary*.jl`: the problems of the clauses, the network on a problem, a run
# stepped one slab at a time that keeps each step's `(q_{n+1}, p_{n+1})`, and the discrete energy
# and charge of those pairs. Each file includes it after its own `using` lines.

const M = MultisymplecticIntegrators
const WF = M.Wave
const SG = M.SineGordon
const PVW = M.PeriodicVectorWave
const ReturnCode = GeometricSolutions.ReturnCode

"""
    fb_problem(kind, T; steps, h, scale = 1, amplitude = 0.8)

The problem of a clause: `:wave` is `Wave` on `(0, 1)` with `A1 = B1 = amplitude · scale`, whose
side data are zero; `:sine_gordon` is `SineGordon` at its default parameters on `(0, 1)`;
`:periodic` is `PeriodicVectorWave.prototype_problem` at its default parameters on `(0, 2π)`.
"""
function fb_problem(
        kind::Symbol, ::Type{T}; steps = 4, h = kind === :periodic ? 0.2 : 0.25,
        scale = 1, amplitude = 0.8) where {T}
    timespan = (zero(T), T(steps * h))
    if kind === :wave
        A = amplitude * scale
        params = (c = 0.5, A1 = A, A2 = 0.0, B1 = A, B2 = 0.0, l = 1.0)
        return WF.problem(T = T, params = params, timespan = timespan, timestep = T(h),
            xstep = T(0.05))
    elseif kind === :sine_gordon
        return SG.problem(T = T, timespan = timespan, timestep = T(h), xstep = T(0.05))
    end
    return PVW.prototype_problem(T = T, timespan = timespan, timestep = T(h))
end

"""The network of a clause on `problem`: its span, its components and the clause's keywords."""
function fb_network(problem; kwargs...)
    D = M.components(problem)
    boundary = D == 2 ? M.Periodic() : M.Dirichlet()
    nfeatures = D == 2 ? 9 : 8
    return FixedBoundaryNetwork(; xspan = M.xspan(problem), D = D,
        x_boundary = boundary, nfeatures = nfeatures, kwargs...)
end

"""
The kinetic coefficient `∂L/∂v₁` at `v = e₁` of each clause's density, written from the density:
`c` for sine-Gordon, `(c v² − w²)/2 − (1 − cos u)`, whose parameters are `(c, velocity)`, and 1 for
`Wave` and `PeriodicVectorWave`, whose kinetic term is `½|v|²`.
"""
function fb_ckin(problem)
    T = eltype(timespan(problem))
    return hasproperty(parameters(problem), :velocity) ? T(parameters(problem).c) : one(T)
end

"""
    fb_steps(problem, ansatz; kwargs...)

A run of `ansatz` on `problem`, one slab at a time through `integrate_step!`, as `integrate` steps
it: the datum `(q₀, p₀)` of the first slab, and for each step its status, its iteration count, the
solver's vector, the pair `(q_{n+1}, p_{n+1})` the coupling hands on, and the trace at the top of
the slab. The keyword arguments go to the integrator.
"""
function fb_steps(problem, ansatz; kwargs...)
    int = GeometricIntegrator(problem, SpaceTimeGalerkin(ansatz, FixedBoundary()); kwargs...)
    solution = GeometricSolution(problem)
    solstep = solutionstep(int, solution[0])
    c = cache(int)
    steps = []
    datum = nothing
    for n in 1:(length(timesteps(solution)) - 1)
        reset!(solstep, timesteps(solution)[n])
        status = M.integrate_step!(current(solstep), history(solstep), parameters(problem),
            int)
        n == 1 && (datum = (q = copy(c.coupling.q0), p = copy(c.coupling.momentum),
            start = c.coupling.start))
        push!(steps,
            (code = status.code, iterations = Int(status.iterations),
                x = copy(c.x), q = copy(c.coupling.q_next), p = copy(c.coupling.p_next),
                trace = M.copy_trace(M.top_trace(c)), converged = c.converged[end]))
        copy!(solution, current(solstep), n)
    end
    return (; int, datum, steps)
end

"""
    discrete_fields(problem, a, q, p, ckin)

The discrete field `u = Σ_j q_j Φ_j` and the discrete Legendre velocity `v_p = Σ_j (p_j / ckin) Φ_j`
of the pair `(q, p)`, and `∂ₓu`, at the nodes of the network's space rule, a column per component.
The clauses that read them run on problems whose lift is zero.
"""
function discrete_fields(a, q, p, ckin)
    S = size(a.Φ, 2)
    u = hcat([a.Φ * q[((d - 1) * S + 1):(d * S)] for d in 1:(a.D)]...)
    v = hcat([a.Φ * p[((d - 1) * S + 1):(d * S)] ./ ckin for d in 1:(a.D)]...)
    w = hcat([a.Φx * q[((d - 1) * S + 1):(d * S)] for d in 1:(a.D)]...)
    return u, v, w
end

"""
    discrete_energy(problem, a, q, p)

The discrete energy `E_h = Σ_r w_r E(u, v_p, ∂ₓu)` of the pair `(q, p)`, with the energy density
written out here: `½ v² + ½ c² w²` for `Wave`, and
`½|v|² + ½ c² |w|² + ½ m² |u|² + ¼ β |u|⁴` for `PeriodicVectorWave`.
"""
function discrete_energy(problem, a, q, p)
    u, v, w = discrete_fields(a, q, p, fb_ckin(problem))
    P = parameters(problem)
    if a.D == 1
        density = v[:, 1] .^ 2 ./ 2 .+ P.c^2 .* w[:, 1] .^ 2 ./ 2
    else
        u2 = sum(u .^ 2; dims = 2)[:, 1]
        density = sum(v .^ 2; dims = 2)[:, 1] ./ 2 .+
                  P.c^2 .* sum(w .^ 2; dims = 2)[:, 1] ./ 2 .+
                  P.m^2 .* u2 ./ 2 .+ P.β .* u2 .^ 2 ./ 4
    end
    return sum(a.weights .* density)
end

"""The discrete charge `J_h = Σ_r w_r (u₁ v_{p,2} − u₂ v_{p,1})` of the pair `(q, p)`."""
function discrete_charge(problem, a, q, p)
    u, v, _ = discrete_fields(a, q, p, fb_ckin(problem))
    return sum(a.weights .* (u[:, 1] .* v[:, 2] .- u[:, 2] .* v[:, 1]))
end

"""The largest relative deviation of a run's discrete energy from that of its datum."""
function energy_drift(problem, a, run)
    E0 = discrete_energy(problem, a, run.datum.q, run.datum.p)
    return maximum(abs(discrete_energy(problem, a, s.q, s.p) - E0) / abs(E0)
    for s in run.steps)
end

"""The first slab of `ansatz` on `problem`, its datum fixed: the integrator, its cache and step."""
function fb_slab(problem, ansatz; kwargs...)
    int = GeometricIntegrator(problem, SpaceTimeGalerkin(ansatz, FixedBoundary()); kwargs...)
    solution = GeometricSolution(problem)
    solstep = solutionstep(int, solution[0])
    reset!(solstep, timesteps(solution)[1])
    c = cache(int)
    M.slab_bottom!(c, c.coupling, problem, ansatz, current(solstep))
    return (; int, c, solstep)
end

"""The residual of the slab at the solver's vector `x`."""
function fb_residual(slab, x)
    b = similar(x)
    M.residual!(b, x, current(slab.solstep), parameters(M.problem(slab.int)), slab.int)
    return b
end
