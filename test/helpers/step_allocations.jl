# The allocations of the steps of a run and of its round-off bound, each warm and through a
# function barrier of concrete argument types. The files that test the round-off bound of a family
# include this; each first runs an integrator of the same types once, so that every method a step
# reaches is compiled.
using GeometricBase: timesteps
using GeometricIntegratorsBase: GeometricIntegratorsBase
using GeometricSolutions: GeometricSolution
using MultisymplecticIntegrators: MultisymplecticIntegrators

isdefined(@__MODULE__, :min_allocated) || include("allocations.jl")

function one_step_allocations(solstep, int)
    @allocated GeometricIntegratorsBase.integrate!(solstep, int)
end

"""
The allocation of each step of a run of the fresh integrator `int` but the first, whose step builds
the caches of the element types that the solve and the bound evaluate in.
"""
function later_step_allocations(int)
    solution = GeometricSolution(GeometricIntegratorsBase.problem(int))
    solstep = GeometricIntegratorsBase.solutionstep(int, solution[0])
    allocations = Int[]
    for n in 1:(length(timesteps(solution)) - 1)
        GeometricIntegratorsBase.reset!(solstep, timesteps(solution)[n])
        push!(allocations, one_step_allocations(solstep, int))
        copy!(solution, GeometricIntegratorsBase.current(solstep), n)
    end
    return allocations[2:end]
end

"""The minimum-of-5 warm allocation of the round-off bound of a step at the iterate `x`."""
function bound_allocations(x, int)
    return min_allocated(
        MultisymplecticIntegrators.roundoff_bound, x, nothing, nothing, int)
end
