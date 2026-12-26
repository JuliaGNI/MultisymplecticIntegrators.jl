# The families, the problems and the distances of the verification of `LeafMethod`. A file that
# includes this one includes `leaf_families.jl` and `leaf_references.jl` first.

# A law `h` on the period L with the exact solution u(t, x) and the data `data(x)`.
function exact_law(h, u, L, tend, step; T = Float64, t₀ = 0, data = x -> u(T(t₀), x))
    return ScalarLawProblem(h; ics_function = (x, p) -> (; u = data.(x)),
        solutions = (; u = (t, x, p) -> u.(t, x)), xspan = (T(0), T(L)), xstep = T(L) / 256,
        timespan = (T(t₀), T(tend)), timestep = T(step))
end

# The norm in L² on the period L, by the uniform rule with 1024 points.
norm₂(f, L) = sqrt(sum(r -> abs2(f(L * r / 1024)), 0:1023) * L / 1024)
# The distance in L² between the density of `a` at θ and u(t, ·).
distance(a, θ, u, t, L) = norm₂(x -> density(a, θ, x) - u(t, x), L)

# The smallest distance of the family from u(t, ·) over the fits from the starts, with its θ.
function projection(a, u, L, t, starts...)
    fits = map(starts) do start
        θ = fit_parameters(a, exact_law(transport, u, L, t + 1, 1; t₀ = t), collect(start))
        (distance(a, θ, u, t, L), θ)
    end
    return argmin(first, fits)
end

transport(u, uₓ, x, p) = u^2 / 2
variable_speed(u, uₓ, x, p) = LeafReferences.speed(x) * u^2 / 2
burgers(u, uₓ, x, p) = u^3 / 6

run_law(p, m) = integrate(p, m; on_failure = :error)
# The largest relative changes of J and H over the run `r` of `m` on `p`, from their values at the
# start. The first trace is the state after the first step.
function drifts(p, m, r)
    P, θ₀ = MultisymplecticIntegrators.LeafSystem(p, m), m.parameters
    J₀ = MultisymplecticIntegrators.leaf_momentum(P, θ₀)
    H₀ = MultisymplecticIntegrators.leaf_energy(P, θ₀)
    return (; momentum = maximum(t -> abs(t.momentum / J₀ - 1), r.traces),
        energy = maximum(t -> abs(t.energy / H₀ - 1), r.traces))
end
order(e) = log2(e[end - 1] / e[end])

# Three Gaussian atoms near the pulse of `LeafReferences`, with its mass, and their fit to it.
function pulse_atoms(T = Float64)
    p = exact_law(transport, LeafReferences.shifted, 1, 1, 1; T)
    shares = (0.4877, 0.3978, 0.1145)
    a = Atoms(erf, T.(shares) .* MultisymplecticIntegrators.mass(p), T(1))
    return a, fit_parameters(a, p, T[0.2678, 0.067, 0.2199, 0.0422, 0.3173, 0.0932])
end
