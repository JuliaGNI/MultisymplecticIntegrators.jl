# The cases of the converged 1D1V Vlasov–Poisson references, read by
# `scripts/low_vlasov_references.jl`, which writes `low_<case>_reference.jl`, and by
# `test/problems/low_vlasov_1d1v.jl`. The fields of a case:
#
#   f0         the initial density (x, v, amplitude) ↦ f₀ on [0, 2π/k) × [-vmax, vmax)
#   amplitude  the amplitude α of the perturbation 1 + α cos(k x)
#   k          the wavenumber of the perturbation
#   vmax       the half width of the velocity interval
#   tend       the final time
#   grid       the points Nx and Nv and the time step dt of the stored run
#   window     the times, both ends included, on which the peak of the field energy is taken
#   omega      the root ω of the dispersion relation 1 = k⁻² ∫ F′(v)/(v - ω/k) dv with the
#              growth rate Im ω > 0, for the two instabilities, where F is f₀ at α = 0
const LOW_REFERENCE_CASES = (;
    landau = let k = 0.5
        (;
            f0 = (x, v, α) -> (1 + α * cos(k * x)) * exp(-v^2 / 2) / sqrt(2π),
            amplitude = 0.5, k, vmax = 6.0, tend = 35.0,
            grid = (; Nx = 64, Nv = 512, dt = 0.003125), window = (24.0, 35.0))
    end,
    two_stream = let k = 0.5
        (;
            f0 = (x, v, α) -> (1 + α * cos(k * x)) * v^2 * exp(-v^2 / 2) / sqrt(2π),
            amplitude = 0.05, k, vmax = 6.0, tend = 40.0,
            grid = (; Nx = 128, Nv = 512, dt = 0.0125), window = (0.0, 40.0),
            omega = 0.2592499317im)
    end,
    # A beam with 10 % of the particles, the mean velocity 4.5 and the width 0.5.
    bump_on_tail = let k = 0.3
        (;
            f0 = (x, v, α) -> (1 + α * cos(k * x)) *
                              (0.9 * exp(-v^2 / 2) + 0.2 * exp(-2 * (v - 4.5)^2)) /
                              sqrt(2π),
            amplitude = -0.03, k, vmax = 10.0, tend = 40.0,
            grid = (; Nx = 128, Nv = 512, dt = 0.0125), window = (0.0, 40.0),
            omega = 1.0012178936 + 0.1980979758im)
    end)
