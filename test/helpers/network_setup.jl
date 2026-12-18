# The shared setup of `test/ansatz/network.jl`: the problem its fixed-boundary testsets read. The
# file includes it after its own `using` lines and the helpers it names.

const M = MultisymplecticIntegrators

function wave_problem(::Type{T}; timespan = (zero(T), T(0.25)), timestep = T(0.05),
        xstep = T(0.05), D = 1) where {T}
    return Wave.problem(
        T = T, D = D, timespan = timespan, timestep = timestep, xstep = xstep)
end
