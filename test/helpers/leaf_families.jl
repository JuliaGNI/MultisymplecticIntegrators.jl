# The families of densities, the problems and the methods of the tests of `LeafMethod`.

using GeometricIntegratorsBase: GeometricIntegrator
using MultisymplecticIntegrators
using MultisymplecticIntegrators: density, variation
using SpecialFunctions: erf

# K atoms θ = (s₁, w₁, s₂, w₂, …) with fixed masses on the period L; g is the primitive of their
# profile.
struct Atoms{K, T, G} <: LeafAnsatz
    g::G
    masses::NTuple{K, T}
    L::T
end
function MultisymplecticIntegrators.primitive(a::Atoms{K}, θ, x) where {K}
    return sum(ntuple(
        k -> a.masses[k] * periodic_sum(a.g, x, θ[2k - 1], θ[2k], a.L) / 2, Val(K)))
end

# A law whose initial data are the density of the family `a` at `θ`, on `n` output points.
function leaf_law(h, a, θ, L, tend, step; T = Float64, n = 256, params = NamedTuple())
    return ScalarLawProblem(h;
        ics_function = (x, p) -> (; u = [T(density(a, θ, y)) for y in x]),
        xspan = (T(0), T(L)), xstep = T(L) / n, timespan = (T(0), T(tend)),
        timestep = T(step), params)
end

# Two sech² atoms of Korteweg–de Vries on the period 32. From `COLLISION` the narrow atom passes
# the wide one before t = 12; from `NEAR` the two interact at once.
const COLLISION = [8.0, 1.25, 24.0, 2.0]
const NEAR = [8.0, 1.25, 14.0, 2.0]
kdv(u, uₓ, x, p) = u^3 / 6 - uₓ^2 / 2
sech_atoms(T = Float64; m = (19.2, 12.0), L = 32) = Atoms(tanh, T.(m), T(L))
function kdv_problem(T = Float64; tend = 12, step = 0.1, θ = COLLISION)
    return leaf_law(kdv, sech_atoms(T), T.(θ), 32, tend, step; T)
end
function kdv_method(T = Float64; θ = COLLISION, nodes = 256)
    return LeafMethod(sech_atoms(T), T.(θ); nodes)
end

# Two Gaussian atoms that move with the speed 1 on the unit period.
const PULSE = [0.3, 0.05, 0.42, 0.08]
gauss_atoms(T = Float64) = Atoms(erf, T.((0.07, 0.03)), T(1))
function transport_problem(T = Float64; tend = 1, step = 0.1)
    return leaf_law(
        (u, uₓ, x, p) -> p.c * u^2 / 2, gauss_atoms(T), T.(PULSE), 1, tend, step;
        T, n = 100, params = (; c = T(1)))
end
transport_method(T = Float64) = LeafMethod(gauss_atoms(T), T.(PULSE); nodes = 128)

# The largest difference of the entries of two collections.
largest(a, b) = maximum(abs, collect(a) .- collect(b))

# The text of the exception of type `E` that `f` throws; anything else fails the test that reads it.
function refusal(f, ::Type{E}) where {E}
    try
        f()
        return "no exception"
    catch e
        return e isa E ? sprint(showerror, e) : "another exception: $(sprint(showerror, e))"
    end
end
