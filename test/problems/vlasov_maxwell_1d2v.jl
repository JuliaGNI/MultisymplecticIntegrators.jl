using GeometricBase: timespan, timestep
using JET
using MultisymplecticIntegrators
using Random: Xoshiro
using SpecialFunctions: erfcx
using Test

const M = MultisymplecticIntegrators

include("../helpers/testsetup.jl")

# A state of `N = 8` particles and three modes whose every entry has a value of its own: seeded
# positions on the whole box, velocities, weights and field coefficients.
function generic_state(T = Float64)
    problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(1)), timestep = 0.1, k = 0.7)
    s = M._vm_setup(problem, VlasovMaxwellSplitting(; nmodes = 3, nx = 2, nv = 2))
    rng = Xoshiro(17)
    N = length(s.x)
    s.x .= s.L .* rand(rng, N)
    s.vx .= randn(rng, N)
    s.vy .= randn(rng, N)
    s.w .= s.L / N .* (0.5 .+ rand(rng, N))
    for c in (s.Ac, s.As, s.Eyc, s.Eys, s.Exc, s.Exs)
        c .= 0.1 .* randn(rng, 3)
    end
    s.A0 = 0.07
    s.Ey0 = -0.05
    return s
end

# The same state in Float64, for references evaluated in the wider type.
to64(s) = M._VMState{Float64}((Float64.(getfield(s, f)) for f in fieldnames(M._VMState))...)

# The fields of the state, written from their Fourier series.
modes(s) = eachindex(s.Ac)
function ref_Ay(s, x)
    s.A0 + sum(s.Ac[m] * cos(m * s.k * x) + s.As[m] * sin(m * s.k * x) for m in modes(s))
end
function ref_Ey(s, x)
    s.Ey0 +
    sum(s.Eyc[m] * cos(m * s.k * x) + s.Eys[m] * sin(m * s.k * x) for m in modes(s))
end
function ref_Ex(s, x)
    sum(s.Exc[m] * cos(m * s.k * x) + s.Exs[m] * sin(m * s.k * x) for m in modes(s))
end

# Composite Simpson rule of `f` on `[0, τ]` with `n` (even) intervals.
function simpson(f, τ, n = 4000)
    t = range(0, τ; length = n + 1)
    return τ / (3n) *
           (f(t[1]) + f(t[end]) + 4 * sum(f, t[2:2:n]) + 2 * sum(f, t[3:2:(n - 1)]))
end

# The sub-flow of the kinetic energy in `x` with the current deposited at the midpoint of each
# straight characteristic, `τ w v_x (cos, sin)(k_m x̄)` with `x̄ = (x + x')/2`, in place of its exact
# line integral. It keeps every other update of the package's sub-flow: the shift of `v_y` that
# keeps `p_y` and the wrap into `[0, L]`.
function midpoint_flow_px!(s, τ)
    T = eltype(s.x)
    K = length(s.Exc)
    dc = zeros(T, K)
    ds = zeros(T, K)
    for p in eachindex(s.x)
        xo = s.x[p]
        xn = xo + τ * s.vx[p]
        s.vy[p] += first(M._vm_potential(s, xo)) - first(M._vm_potential(s, xn))
        xm = (xo + xn) / 2
        for m in 1:K
            km = m * s.k
            dc[m] += τ * s.w[p] * s.vx[p] * cos(km * xm)
            ds[m] += τ * s.w[p] * s.vx[p] * sin(km * xm)
        end
        s.x[p] = mod(xn, s.L)
    end
    s.Exc .-= (2 / s.L) .* dc
    s.Exs .-= (2 / s.L) .* ds
    return true
end

# The maximal Gauss residual of `nsteps` symmetric steps whose middle sub-flow is `flow_px!`.
function max_gauss_residual(problem, method, flow_px!, nsteps)
    s = M._vm_setup(problem, method)
    h = timestep(problem)
    half = h / 2
    g = M._vm_gauss_residual(s)
    for _ in 1:nsteps
        M._vm_flow_E!(s, half)
        M._vm_flow_B!(s, half)
        M._vm_flow_py!(s, half)
        flow_px!(s, h)
        M._vm_flow_py!(s, half)
        M._vm_flow_B!(s, half)
        M._vm_flow_E!(s, half)
        g = max(g, M._vm_gauss_residual(s))
    end
    return g
end

relative_drift(E) = maximum(abs.(E .- E[1])) / E[1]

# The bound of the Gauss residual after `n` steps of `N` particles and `K` modes, from a count of
# the roundings of the operations, each counted as eps(T), twice the unit round-off, which also
# covers the second-order terms; in units of `R = (2/L) Σ w`, the largest |ρ^{c,s}_m|:
# - the loading and the diagnostic each sum the density of N particles (N - 1 additions, a product
#   and the scale 2/L), the loading divides by k_m, and the residual multiplies by k_m and
#   subtracts: 2(√N + 2) + 4 = 2√N + 8;
# - one step changes E_x by the deposit of H_{p_x}: N terms w (sin(k_m x') - sin(k_m x))/k_m of
#   three roundings each, N - 1 additions and the scale 2/L on terms of size 2 Σ w/k_m, and the
#   subtraction from E_x: 2(3 + √N + 1) + 1 = 2√N + 9. The sines telescope exactly, because the
#   deposit and the density read the same stored positions, except for a particle that wraps:
#   `mod(x', L)` and the two phases k_m x round by at most eps k_m 2L = 4π m eps each, 12π K per
#   step.
# The bound is statistical in both N and n: the roundings of the N - 1 additions of a sum, and those
# of successive steps, are independent in sign and add like a random walk, as √N and √n.
function gauss_bound(T, R, N, K, n)
    return eps(T) * R * (2 * sqrt(N) + 8 + sqrt(n) * (2 * sqrt(N) + 9 + 12π * K))
end
function gauss_bound(r, problem, method)
    T = eltype(r.times)
    R = 2 * sum(r.weights) / xspan(problem)[2]
    return gauss_bound(T, R, length(r.positions), method.nmodes, length(r.times) - 1)
end

# The bound of the p_y residual after `n` steps, from the same count, on the scale `S`:
# - a flow of H_E sums E_y(x) of 2K + 1 terms, scales it by τ and adds it to v_y (2K + 3 roundings
#   on τ|E_y| and one on |v_y|), and shifts each coefficient of A_y by τ times that of E_y, which
#   moves the evaluated A_y(x) by the roundings of the shift (one on τ|E_y|, one on |A|) and of two
#   evaluations of 2K + 1 terms (4K + 4 on |A|); a step holds two flows of H_E;
# - H_{p_x} adds A_y(x) - A_y(x') to v_y (two roundings on |A|, one on |v_y|), and a wrap moves
#   each phase as for the Gauss law, 12π K on |A|;
# - the loading and the diagnostic add three on |p_y|.
# Here |A| is the sum of the absolute coefficients of A_y, |E_y| that of E_y, and
# |v_y| ≤ |p_y| + |A|. The scale S is max|p_y(t₀)|, or the bound on |A| or τ|E_y| that the field
# energies give where it is larger, so |v_y| ≤ 2S, and one step rounds at most
# c = 12K + 26 + 12π K times on S. The roundings of successive steps are independent in sign and add
# like a random walk, as √n.
function py_bound(r, problem, method)
    T = eltype(r.times)
    K = method.nmodes
    n = length(r.times) - 1
    L = xspan(problem)[2]
    P = maximum(abs, M._vm_setup(problem, method).py0)
    EEy = maximum(r.Ey_energy)
    # (L/4) Σ c² ≤ E for the 2K + 1 coefficients of E_y, and (L/4) k² Σ c² ≤ E_Bz for the 2K
    # coefficients A^{c,s}_m; the mean A_0 moves by at most τ |E_{y,0}| per half step
    Ey_sum = sqrt((2K + 1) * 4 * EEy / L)
    A = (r.times[end] - r.times[1]) * sqrt(2 * EEy / L) +
        sqrt(2K * 4 * maximum(r.Bz_energy) / (L * problem.k^2))
    S = max(P, A, timestep(problem) / 2 * Ey_sum)
    return eps(T) * S * (3 + (12K + 26 + 12π * K) * sqrt(n))
end

# Entrywise agreement of two results of arithmetic within 8 eps(T): relative to each entry, and
# absolute to the largest entry of `b`.
function agrees(a, b, T)
    all(isapprox.(a, b; rtol = 8 * eps(T), atol = 8 * eps(T) * maximum(abs, b)))
end

# Entrywise agreement of two residual histories at round-off: within 8 eps(T) times `scale`, the
# size of the terms that the residual cancels.
residual_agrees(a, b, T, scale) = all(abs.(a .- b) .<= 8 * eps(T) * scale)

@testset "Vlasov–Maxwell 1D2V (Weibel, exact Hamiltonian splitting)" begin
    @testset "Problem and method: values and accessors" begin
        problem = VlasovMaxwell1D2VProblem(; timespan = (0, 35), timestep = 0.1)
        @test problem isa VlasovMaxwell1D2VProblem{Float64}
        @test timespan(problem) === (0.0, 35.0)
        @test timestep(problem) === 0.1
        @test xspan(problem) === (0.0, 2π / 1.25)
        @test xspan(VlasovMaxwell1D2VProblem(; timespan = (0.0, 1.0), timestep = 0.1,
            k = 0.5)) === (0.0, 4π)
        p32 = VlasovMaxwell1D2VProblem(; timespan = (0.0f0, 1.0f0), timestep = 0.1)
        @test p32 isa VlasovMaxwell1D2VProblem{Float32}
        @test timestep(p32) === 0.1f0
        @test xspan(p32) === (0.0f0, 2 * Float32(π) / 1.25f0)

        method = VlasovMaxwellSplitting()
        @test (method.nmodes, method.nx, method.nv) === (4, 32, 64)
        m32 = VlasovMaxwellSplitting(; nmodes = Int32(3), nx = Int32(5), nv = Int32(6))
        @test (m32.nmodes, m32.nx, m32.nv) === (3, 5, 6)
    end

    @testset "Loading: nodes, weights, initial fields: $T" for T in (Float32, Float64)
        problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(1)), timestep = T(0.1),
            k = T(0.7), v_beam = T(0.4), sigma = (T(0.03), T(0.05)), beta0 = T(2.0e-3))
        method = VlasovMaxwellSplitting(; nmodes = 3, nx = 2, nv = 4)
        s = M._vm_setup(problem, method)
        @testset "element type of $name" for name in (:x, :vx, :vy, :w, :py0, :A0, :Ac, :As,
            :Ey0, :Eyc, :Eys, :Exc, :Exs)
            assert_no_upcast(getfield(s, name), T)
        end
        L = 2π / 0.7
        N = 4 * 2 * 2
        @test length(s.x) == N
        @test agrees(s.w, fill(L / N, N), T)
        # the four nodes of (ix, j) = (1, 1): x = L/4, r₂(1) = 1/2 and r₃(1) = 1/3, with the
        # quantiles Φ⁻¹(3/4) and Φ⁻¹(1/3); erfcinv is accurate to a few ulp in Float64, and
        # the loading rounds the speed to T
        vrtol = 8 * eps(T)
        z34 = 0.6744897501960817
        z13 = -0.4307272992954576
        dvx = 0.03 * z34
        dvy = 0.4 + 0.05 * z13
        @test agrees(s.x[1:4], fill(L / 4, 4), T)
        @test all(isapprox.(s.vx[1:4], [-dvx, -dvx, dvx, dvx]; rtol = vrtol))
        @test all(isapprox.(s.vy[1:4], [-dvy, dvy, -dvy, dvy]; rtol = vrtol))
        # (ix, j) = (1, 2): r₂(2) = 1/4 and r₃(2) = 2/3, so |v_x| = σ_x Φ⁻¹(5/8)
        @test isapprox(abs(s.vx[5]), 0.03 * 0.31863936396437515; rtol = vrtol)
        @test isapprox(abs(s.vy[5]), 0.4 + 0.05 * 0.4307272992954576; rtol = vrtol)
        # (ix = 2): x = 3L/4
        @test agrees(s.x[9:16], fill(3L / 4, 8), T)
        # the fields: A^s_1 = beta0 / k, every other A and E_y coefficient zero
        @test isapprox(s.As[1], 2.0e-3 / 0.7; rtol = 8 * eps(T))
        @test s.As[2:3] == zeros(T, 2)
        @test s.Ac == zeros(T, 3)
        @test s.A0 === zero(T) && s.Ey0 === zero(T)
        @test s.Eyc == zeros(T, 3) && s.Eys == zeros(T, 3)
        # E_x solves the Gauss law of the loaded particles
        @test M._vm_gauss_residual(s) <= 8 * eps(T)
        # p_y(t₀) = v_y + A_y(x), with A_y from its Fourier series in Float64
        @test agrees(s.py0, s.vy .+ ref_Ay.(Ref(to64(s)), Float64.(s.x)), T)
    end

    @testset "Nodes lie in [0, L), $T" for T in (Float32, Float64)
        # the last node rounds to L where (2nx - 1)/(2nx) rounds to 1, from nx ≈ 2^23 in Float32
        L = 2 * T(π) / T(1.25)
        @testset "nx = $nx" for nx in (1, 3, 2^23 + 2, 2^24, 2^60)
            xs = [M._vm_node(L, ix, nx) for ix in (1, 2, nx - 1, nx) if 1 <= ix <= nx]
            @test all(x -> zero(T) <= x < L, xs)
            @test eltype(xs) === T
        end
        @test isapprox(M._vm_node(L, 2, 4), 3L / 8; rtol = 8 * eps(T))
        # a box of length floatmax/2, whose length times 2ix - 1 = 3 overflows
        problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(1)), timestep = T(0.1),
            k = 2 * 2 * T(π) / floatmax(T))
        Lmax = xspan(problem)[2]
        @test isfinite(Lmax) && !isfinite(3 * Lmax)
        s = M._vm_setup(problem, VlasovMaxwellSplitting(; nmodes = 1, nx = 2, nv = 2))
        @test all(x -> zero(T) <= x < Lmax, s.x)
    end

    @testset "Gauss law from a loading of non-uniform density: $T" for T in (Float32, Float64)
        # a loading whose density is not one: the solved E_x is far from zero and still meets
        # the residual's definition at round-off
        problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(1)), timestep = T(0.1))
        s = M._vm_setup(problem, VlasovMaxwellSplitting(; nmodes = 3, nx = 2, nv = 2))
        s.x .= T[0.3, 0.3, 0.3, 0.3, 4.1, 4.1, 4.1, 4.1]
        M._vm_solve_gauss!(s)
        assert_no_upcast((; s.Exc, s.Exs), T)
        @test maximum(abs, s.Exc) + maximum(abs, s.Exs) > 0.1
        @test M._vm_gauss_residual(s) <= 8 * eps(T)
        # and the residual reads a wrong E_x
        s.Exs[2] += 1000 * 8 * eps(T)
        @test M._vm_gauss_residual(s) > 8 * eps(T)
    end

    @testset "Sub-flows and diagnostics against their formulas: $T" for T in (Float32, Float64)
        τ = T(0.3)
        rtol = 64 * eps(T)
        @testset "Fields at a point" begin
            s = generic_state(T)
            r = to64(s)
            for x in T.((0.0, 1.3, 7.9))
                Ay, Bz = M._vm_potential(s, x)
                @test isapprox(Ay, ref_Ay(r, x); rtol)
                δ = 1.0e-5
                @test isapprox(Bz, (ref_Ay(r, x + δ) - ref_Ay(r, x - δ)) / 2δ;
                    rtol = max(rtol, 1.0e-8))
                Ex, Ey = M._vm_electric(s, x)
                @test isapprox(Ex, ref_Ex(r, x); rtol)
                @test isapprox(Ey, ref_Ey(r, x); rtol)
            end
        end

        @testset "H_E" begin
            s = generic_state(T)
            r = to64(s)
            M._vm_flow_E!(s, τ)
            @test s.x == r.x
            @test isapprox(s.vx, r.vx .+ τ .* ref_Ex.(Ref(r), r.x); rtol)
            @test isapprox(s.vy, r.vy .+ τ .* ref_Ey.(Ref(r), r.x); rtol)
            @test isapprox(s.A0, r.A0 - τ * r.Ey0; rtol)
            @test isapprox(s.Ac, r.Ac .- τ .* r.Eyc; rtol)
            @test isapprox(s.As, r.As .- τ .* r.Eys; rtol)
            @test (s.Ey0, s.Eyc, s.Eys, s.Exc, s.Exs) == (r.Ey0, r.Eyc, r.Eys, r.Exc, r.Exs)
        end

        @testset "H_B" begin
            s = generic_state(T)
            r = to64(s)
            M._vm_flow_B!(s, τ)
            k2 = [(m * r.k)^2 for m in modes(r)]
            @test isapprox(s.Eyc, r.Eyc .+ τ .* k2 .* r.Ac; rtol)
            @test isapprox(s.Eys, r.Eys .+ τ .* k2 .* r.As; rtol)
            @test (s.x, s.vx, s.vy, s.A0, s.Ac, s.As, s.Ey0, s.Exc, s.Exs) ==
                  (r.x, r.vx, r.vy, r.A0, r.Ac, r.As, r.Ey0, r.Exc, r.Exs)
        end

        @testset "H_py" begin
            s = generic_state(T)
            r = to64(s)
            M._vm_flow_py!(s, τ)
            Bz(x) = last(M._vm_potential(r, x))
            @test isapprox(s.vx, r.vx .+ τ .* r.vy .* Bz.(r.x); rtol)
            @test isapprox(s.Ey0, r.Ey0 - τ * sum(r.w .* r.vy) / r.L; rtol)
            for m in modes(r)
                km = m * r.k
                @test isapprox(s.Eyc[m],
                    r.Eyc[m] - τ * 2 / r.L * sum(r.w .* r.vy .* cos.(km .* r.x)); rtol)
                @test isapprox(s.Eys[m],
                    r.Eys[m] - τ * 2 / r.L * sum(r.w .* r.vy .* sin.(km .* r.x)); rtol)
            end
            @test (s.x, s.vy, s.A0, s.Ac, s.As, s.Exc, s.Exs) ==
                  (r.x, r.vy, r.A0, r.Ac, r.As, r.Exc, r.Exs)
        end

        @testset "H_px" begin
            s = generic_state(T)
            r = to64(s)
            # a time long enough that paths leave the box on both sides
            τ = T(4)
            @test M._vm_flow_px!(s, τ) === true
            xn = r.x .+ τ .* r.vx
            @test any(<(0), xn) && any(>=(r.L), xn)
            @test isapprox(s.x, mod.(xn, r.L); rtol)
            @test isapprox(s.vy, r.vy .+ ref_Ay.(Ref(r), r.x) .- ref_Ay.(Ref(r), xn); rtol)
            for m in modes(r)
                km = m * r.k
                # the current integrated along each path by quadrature
                jc = sum(r.w[p] *
                         simpson(t -> r.vx[p] * cos(km * (r.x[p] + t * r.vx[p])), τ)
                for p in eachindex(r.x))
                js = sum(r.w[p] *
                         simpson(t -> r.vx[p] * sin(km * (r.x[p] + t * r.vx[p])), τ)
                for p in eachindex(r.x))
                # Simpson's error bound τ h⁴ max|f⁗| / 180, h = τ/n, f⁗ = v_x (k_m v_x)⁴ (cos, sin)
                bound = 2 / r.L * sum(r.w[p] * τ * (τ / 4000)^4 * abs(r.vx[p]) *
                            (km * abs(r.vx[p]))^4 / 180 for p in eachindex(r.x))
                atol = bound + 64 * eps(T)
                @test isapprox(s.Exc[m], r.Exc[m] - 2 / r.L * jc; atol)
                @test isapprox(s.Exs[m], r.Exs[m] - 2 / r.L * js; atol)
            end
            @test (s.vx, s.A0, s.Ac, s.As, s.Ey0, s.Eyc, s.Eys) ==
                  (r.vx, r.A0, r.Ac, r.As, r.Ey0, r.Eyc, r.Eys)

            # a non-finite path stops the flow before it moves that particle
            s = generic_state(T)
            s.vx[3] = Inf
            x3 = s.x[3]
            @test M._vm_flow_px!(s, τ) === false
            @test s.x[3] == x3
        end

        @testset "Gauss law and diagnostics" begin
            s = generic_state(T)
            r = to64(s)
            M._vm_solve_gauss!(s)
            for m in modes(r)
                km = m * r.k
                @test isapprox(s.Exs[m], 2 / r.L * sum(r.w .* cos.(km .* r.x)) / km; rtol)
                @test isapprox(s.Exc[m], -2 / r.L * sum(r.w .* sin.(km .* r.x)) / km; rtol)
            end
            s = generic_state(T)
            r = to64(s)
            s.py0 .= r.vy .+ ref_Ay.(Ref(r), r.x)
            s.py0[5] += 3.0e-3
            Ekin, EEx, EEy, EBz, g, py = M._vm_diagnostics(s)
            L = r.L
            k2 = [(m * r.k)^2 for m in modes(r)]
            @test isapprox(Ekin, sum(r.w .* (r.vx .^ 2 .+ r.vy .^ 2)) / 2; rtol)
            @test isapprox(EEx, L / 4 * sum(r.Exc .^ 2 .+ r.Exs .^ 2); rtol)
            @test isapprox(EEy, L / 2 * r.Ey0^2 + L / 4 * sum(r.Eyc .^ 2 .+ r.Eys .^ 2); rtol)
            @test isapprox(EBz, L / 4 * sum(k2 .* (r.Ac .^ 2 .+ r.As .^ 2)); rtol)
            # the residual of this E_x is far above round-off, so the reference holds in T
            gref = maximum(
                max(abs(m * r.k * r.Exs[m] - 2 / L * sum(r.w .* cos.(m * r.k .* r.x))),
                    abs(-m * r.k * r.Exc[m] - 2 / L * sum(r.w .* sin.(m * r.k .* r.x))))
            for m in modes(r))
            @test isapprox(g, gref; rtol)
            # every p_y but one holds to round-off of v_y and A_y, eps(T) of O(1) values
            @test isapprox(py, 3.0e-3; atol = 16 * eps(T))
        end

        @testset "One step and its non-finite states" begin
            s = generic_state(T)
            r = deepcopy(s)
            @test M._vm_step!(s, τ) === true
            for (f, t) in ((M._vm_flow_E!, τ / 2), (M._vm_flow_B!, τ / 2),
                (M._vm_flow_py!, τ / 2), (M._vm_flow_px!, τ), (M._vm_flow_py!, τ / 2),
                (M._vm_flow_B!, τ / 2), (M._vm_flow_E!, τ / 2))
                f(r, t)
            end
            @testset "the step is the seven sub-flows: $name" for name in (:x, :vx, :vy, :A0,
                :Ac, :As, :Ey0, :Eyc, :Eys, :Exc, :Exs)
                @test agrees(getfield(s, name), getfield(r, name), T)
            end
            @test M._vm_isfinite(generic_state(T))
            @testset "$name" for name in (:x, :vx, :vy, :Ac, :As, :Eyc, :Eys, :Exc, :Exs)
                s = generic_state(T)
                getfield(s, name)[2] = NaN
                @test !M._vm_isfinite(s)
            end
            @testset "$name" for name in (:A0, :Ey0)
                s = generic_state(T)
                setfield!(s, name, T(Inf))
                @test !M._vm_isfinite(s)
            end
            # a field that leaves the finite numbers during the step, with every path finite
            s = generic_state(T)
            s.Eyc[1] = floatmax(T)
            @test M._vm_step!(s, τ) === false
        end

        @testset "The result of integrate is the stepped state" begin
            problem = VlasovMaxwell1D2VProblem(; timespan = (T(0.5), T(0.8)),
                timestep = 0.1, k = 0.7, beta0 = 0.05)
            method = VlasovMaxwellSplitting(; nmodes = 2, nx = 3, nv = 4)
            res = integrate(problem, method)
            s = M._vm_setup(problem, method)
            hist = [M._vm_diagnostics(s)]
            for _ in 1:3
                M._vm_step!(s, T(0.1))
                push!(hist, M._vm_diagnostics(s))
            end
            @test res.times ≈ [0.5, 0.6, 0.7, 0.8]
            @test agrees(res.positions, s.x, T)
            @test agrees(res.velocities, [s.vx'; s.vy'], T)
            @test agrees(res.weights, s.w, T)
            @testset "$name" for (i, name) in enumerate((:kinetic_energy, :Ex_energy,
                :Ey_energy, :Bz_energy))
                @test agrees(res[name], getindex.(hist, i), T)
            end
            @test residual_agrees(res.gauss_residual, getindex.(hist, 5), T,
                2 / s.L * sum(s.w))
            @test residual_agrees(res.py_residual, getindex.(hist, 6), T,
                maximum(abs, s.py0))
        end
    end

    @testset "The Weibel run" begin
        problem = VlasovMaxwell1D2VProblem(; timespan = (0, 35), timestep = 0.1)
        method = VlasovMaxwellSplitting()
        r = integrate(problem, method)
        s0 = M._vm_setup(problem, method)
        L = xspan(problem)[2]
        N = 4096
        @test length(r.times) == 351
        @test r.times[1] === 0.0
        @test isapprox(r.times[end], 35.0; rtol = 8 * eps(Float64))
        @test size(r.velocities) == (2, N)
        @test length(r.positions) == N
        @test agrees(r.weights, fill(L / N, N), Float64)
        @test agrees(r.total_energy,
            r.kinetic_energy .+ r.Ex_energy .+ r.Ey_energy .+ r.Bz_energy, Float64)
        @test maximum(r.Bz_energy) / r.Bz_energy[1] > 50
        @test relative_drift(r.total_energy) < 1.0e-3
        # the Gauss law and p_y hold to the round-off of the operations, the bounds above
        G = gauss_bound(r, problem, method)
        @test maximum(r.gauss_residual) <= G
        @test maximum(r.py_residual) <= py_bound(r, problem, method)
        @test isapprox(r.Bz_energy[1], L * 1.0e-3^2 / 4; rtol = 8 * eps(Float64))
        @test all(x -> 0 <= x <= L, r.positions)
        # the particles moved
        @test any(x -> !(x in r.positions), s0.x)

        @testset "The non-telescoping control breaks the Gauss law" begin
            # the must-fail threshold is the pass bound G of the same run
            g_mid = max_gauss_residual(problem, method, midpoint_flow_px!, 350)
            @test g_mid > G
            # the control's harness reproduces the package's run with the package's sub-flow
            @test max_gauss_residual(problem, method, M._vm_flow_px!, 350) <= G
        end
    end

    @testset "The Weibel growth rate against its linear dispersion relation: $T" for T in (
        Float64, Float32)
        # The seed is small enough that the mode stays linear up to t = 35, and large enough that
        # the round-off of a Float32 run does not change the rate: at 1e-6 it moves it by 1.4 %.
        problem = VlasovMaxwell1D2VProblem(;
            timespan = (T(0), T(35)), timestep = T(0.1), beta0 = T(1.0e-5))
        r = integrate(problem, VlasovMaxwellSplitting(nmodes = 2, nx = 16, nv = 64))
        @test isapprox(r.times[201], 20; rtol = 8 * eps(T))
        @test isapprox(r.times[351], 35; rtol = 8 * eps(T))
        # `B_z` grows as exp(γ t), so its energy grows as exp(2 γ t).
        rate = log(r.Bz_energy[351] / r.Bz_energy[201]) /
               (2 * (r.times[351] - r.times[201]))
        # The relation of two symmetric Maxwellian beams with immobile ions for real γ > 0:
        # γ² + k² + 1 = (v_b² + σ_y²)/σ_x² (1 - √π y erfcx(y)), y = γ/(√2 k σ_x).
        k, v_b, σ_x, σ_y = 1.25, 0.3, 0.02, 0.02
        function relation(γ)
            y = γ / (sqrt(2) * k * σ_x)
            return γ^2 + k^2 + 1 - (v_b^2 + σ_y^2) / σ_x^2 * (1 - sqrt(π) * y * erfcx(y))
        end
        # Its root by bisection.
        a, b = 0.05, 0.4
        @test relation(a) < 0 < relation(b)
        for _ in 1:50
            γ = (a + b) / 2
            relation(γ) < 0 ? (a = γ) : (b = γ)
        end
        # The run differs from the root by less than 1 %; a current of 0.9 times its value gives
        # a rate 4.7 % below the root, outside the bound.
        @test isapprox(rate, a; rtol = 0.02)
    end

    @testset "Guards" begin
        span = (0.0, 1.0)
        h = 0.1
        @testset "k = $k" for k in (0, -1, Inf)
            @test_throws r"^ArgumentError: k must be finite and positive, got" VlasovMaxwell1D2VProblem(;
                timespan = span, timestep = h, k)
        end
        @test_throws r"^ArgumentError: k must not be a Bool, got true$" VlasovMaxwell1D2VProblem(;
            timespan = span, timestep = h, k = true)
        @test_throws r"^ArgumentError: k must be finite and positive, got Inf$" VlasovMaxwell1D2VProblem(;
            timespan = (0.0f0, 1.0f0), timestep = h, k = 1.0e300)
        @testset "k = $k, $T" for T in (Float32, Float64),
            k in (floatmin(T), nextfloat(zero(T)))

            @test_throws r"^ArgumentError: the period 2π/k must be finite, got k = " VlasovMaxwell1D2VProblem(;
                timespan = (T(0), T(1)), timestep = h, k)
        end
        @testset "nmodes * k = $T(Inf)" for T in (Float32, Float64)
            problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(1)), timestep = h,
                k = floatmax(T) / 2)
            @test_throws r"^ArgumentError: the highest wave number nmodes \* k must be finite, got 4 \* " integrate(
                problem, VlasovMaxwellSplitting(; nx = 1, nv = 2))
            # the wave number of one mode is finite: the guard admits it, and the run of a box
            # of length 7e-308 or 4e-38 stops at its first step
            @test_throws r"^ArgumentError: the state is not finite after step 1$" integrate(
                problem, VlasovMaxwellSplitting(; nmodes = 1, nx = 1, nv = 2))
        end
        @testset "sigma = $sigma" for sigma in ((0.0, 0.02), (0.02, -0.01), (Inf, 0.02),
            (0.02, NaN))
            @test_throws r"^ArgumentError: sigma must be finite and positive, got" VlasovMaxwell1D2VProblem(;
                timespan = span, timestep = h, sigma)
        end
        @test_throws r"^ArgumentError: sigma must be a pair of reals, got 0.02$" VlasovMaxwell1D2VProblem(;
            timespan = span, timestep = h, sigma = 0.02)
        @test_throws r"^ArgumentError: sigma must be a pair of reals, got" VlasovMaxwell1D2VProblem(;
            timespan = span, timestep = h, sigma = (0.02, 0.02, 0.02))
        @test_throws r"^ArgumentError: v_beam must be finite, got NaN$" VlasovMaxwell1D2VProblem(;
            timespan = span, timestep = h, v_beam = NaN)
        @test_throws r"^ArgumentError: beta0 must be finite, got NaN$" VlasovMaxwell1D2VProblem(;
            timespan = span, timestep = h, beta0 = NaN)
        @test_throws r"^ArgumentError: beta0 must be finite, got Inf$" VlasovMaxwell1D2VProblem(;
            timespan = span, timestep = h, beta0 = Inf)
        @test_throws r"^ArgumentError: the element type must be Float32 or Float64, got BigFloat$" VlasovMaxwell1D2VProblem(;
            timespan = (big(0.0), big(1.0)), timestep = h)
        @test_throws r"^ArgumentError: the element type must be Float32 or Float64, got Float16$" VlasovMaxwell1D2VProblem(;
            timespan = (Float16(0), Float16(1)), timestep = h)
        @test_throws r"^ArgumentError: timespan \(0.0, 0.05\) holds no step of 0.1$" VlasovMaxwell1D2VProblem(;
            timespan = (0.0, 0.05), timestep = h)
        @test_throws r"^ArgumentError: timestep must be finite and positive, got" VlasovMaxwell1D2VProblem(;
            timespan = span, timestep = 0.0)
        @testset "timespan $tspan, timestep = $dt" for (tspan, dt) in ((
            (0.0, 1.0), 1.0e-300),
            ((0.0f0, 1.0f0), 1.0f-30), ((0.0, 1.0e20), 1.0e-3))
            @test_throws r"^ArgumentError: timespan \(.*\) holds too many steps of " VlasovMaxwell1D2VProblem(;
                timespan = tspan, timestep = dt)
        end
        @test VlasovMaxwell1D2VProblem(; timespan = (0.0, 1.0e15), timestep = 1.0e-3) isa
              VlasovMaxwell1D2VProblem{Float64}
        @testset "timestep = $dt" for dt in (-0.1, Inf, NaN)
            @test_throws r"^ArgumentError: timestep must be finite and positive, got" VlasovMaxwell1D2VProblem(;
                timespan = span, timestep = dt)
        end
        @test_throws r"^ArgumentError: timespan must increase" VlasovMaxwell1D2VProblem(;
            timespan = (1.0, 0.0), timestep = h)
        # one step exactly is enough
        @test VlasovMaxwell1D2VProblem(; timespan = (0.0, 0.1), timestep = h) isa
              VlasovMaxwell1D2VProblem{Float64}

        @testset "positional constructors, $T" for T in (Float32, Float64)
            args = ((T(0), T(1)), T(0.1), T(1.25), T(0.3), (T(0.02), T(0.03)), T(1.0e-3))
            kw = VlasovMaxwell1D2VProblem(; timespan = args[1], timestep = args[2],
                k = args[3], v_beam = args[4], sigma = args[5], beta0 = args[6])
            @testset "$name" for (name, p) in ((
                "untyped", VlasovMaxwell1D2VProblem(args...)),
                ("typed", VlasovMaxwell1D2VProblem{T}(args...)))
                @test p isa VlasovMaxwell1D2VProblem{T}
                @test all(n -> getfield(p, n) === getfield(kw, n),
                    fieldnames(VlasovMaxwell1D2VProblem))
            end
            bad = (args[1], args[2], T(-1.25), args[4:end]...)
            @test_throws r"^ArgumentError: k must be finite and positive, got -1.25" VlasovMaxwell1D2VProblem(bad...)
            @test_throws r"^ArgumentError: k must be finite and positive, got -1.25" VlasovMaxwell1D2VProblem{T}(bad...)
            @test_throws r"^ArgumentError: timestep must be finite and positive, got" VlasovMaxwell1D2VProblem(
                args[1], -args[2], args[3:end]...)
            @test_throws r"^ArgumentError: sigma must be finite and positive, got" VlasovMaxwell1D2VProblem(
                args[1:4]..., (T(0.02), zero(T)), args[6])
        end
        @test_throws r"^ArgumentError: the element type must be Float32 or Float64, got Float16$" VlasovMaxwell1D2VProblem(
            (Float16(0), Float16(1)), Float16(0.1), Float16(1.25), Float16(0.3),
            (Float16(0.02), Float16(0.02)), Float16(1.0e-3))

        @testset "$name = $n" for name in (:nmodes, :nx, :nv), n in (0, -2)

            pattern = Regex("^ArgumentError: $name must be ≥ 1, got $n\$")
            @test_throws pattern VlasovMaxwellSplitting(; (name => n,)...)
        end
        @testset "$name = true" for name in (:nmodes, :nx, :nv)
            pattern = Regex("^ArgumentError: $name must be an integer, not a Bool, got true\$")
            @test_throws pattern VlasovMaxwellSplitting(; (name => true,)...)
        end
        @test_throws r"^ArgumentError: nv must be even, got 63$" VlasovMaxwellSplitting(;
            nv = 63)
        @testset "$name = typemax(UInt64)" for name in (:nmodes, :nx, :nv)
            pattern = Regex(
                "^ArgumentError: $name must be ≤ typemax\\(Int\\), got $(typemax(UInt64))\$")
            @test_throws pattern VlasovMaxwellSplitting(; (name => typemax(UInt64),)...)
        end
        @testset "nx = $nx, nv = $nv" for (nx, nv) in ((2^61, 4), (2, 2^62), (2^30, 2^32))
            @test_throws r"^ArgumentError: 2 nx nv must be ≤ typemax\(Int\), got nx = " VlasovMaxwellSplitting(;
                nx, nv)
        end
        @test VlasovMaxwellSplitting(; nx = 2^30, nv = 2^31).nx == 2^30
        @test VlasovMaxwellSplitting(3, 5, 6) isa VlasovMaxwellSplitting
        @test VlasovMaxwellSplitting(; nmodes = 1, nx = 1, nv = 2) isa
              VlasovMaxwellSplitting

        @testset "A non-finite state names its step" begin
            @testset "beta0 = $beta0" for beta0 in (1.0f30, 1.0e300)
                T = typeof(beta0)
                problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(2)),
                    timestep = T(0.1), beta0)
                @test_throws r"^ArgumentError: the state is not finite after step [1-9][0-9]*$" integrate(
                    problem, VlasovMaxwellSplitting(; nx = 4, nv = 4))
            end
            # runs beyond the stability limit of the light waves, h k_m > 2, diverge with every
            # position finite until a phase k_m x' overflows
            @testset "diverging run, $T, k = $k, h = $dt" for T in (Float32, Float64),
                (k, dt, n) in ((1.25, 1.0, 400), (6.0, 0.1, 400), (10.0, 0.1, 2000))

                problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(dt * n)),
                    timestep = T(dt), k = T(k))
                @test_throws r"^ArgumentError: the state is not finite after step [1-9][0-9]*$" integrate(
                    problem, VlasovMaxwellSplitting(; nx = 8, nv = 16))
            end
            # a finite position whose highest phase overflows stops the flow before it moves
            @testset "overflowing phase, $T" for T in (Float32, Float64)
                s = generic_state(T)
                s.vx[3] = floatmax(T) / 2
                x3 = s.x[3]
                @test isfinite(s.x[3] + s.vx[3])
                @test M._vm_flow_px!(s, one(T)) === false
                @test s.x[3] == x3
            end
        end
    end

    @testset "Zero seed field and zero beam velocity: $T" for T in (Float32, Float64)
        problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(1)), timestep = 0.1,
            beta0 = 0.0)
        method = VlasovMaxwellSplitting()
        r = integrate(problem, method)
        @test length(r.times) == 11
        @test maximum(r.Bz_energy) < 1.0e-28
        @test maximum(r.gauss_residual) <= gauss_bound(r, problem, method)
        problem0 = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(1)), timestep = 0.1,
            v_beam = 0.0)
        method0 = VlasovMaxwellSplitting(; nx = 8, nv = 16)
        r0 = integrate(problem0, method0)
        @test all(isfinite, r0.total_energy)
        @test relative_drift(r0.total_energy) < 1.0e-3
        @test maximum(r0.py_residual) <= py_bound(r0, problem0, method0)
    end

    @testset "Float32, inference and JET: $T" for T in (Float32, Float64)
        problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(4)), timestep = T(0.1))
        method = VlasovMaxwellSplitting(; nx = 8, nv = 16)
        r = @inferred integrate(problem, method)
        assert_no_upcast(r, T)
        @test length(r.times) == 41
        @test maximum(r.gauss_residual) <= gauss_bound(r, problem, method)
        @test maximum(r.py_residual) <= py_bound(r, problem, method)
        @test relative_drift(r.total_energy) < 1.0e-3
        @test isapprox(r.Bz_energy[1], xspan(problem)[2] * T(1.0e-3)^2 / 4;
            rtol = 8 * eps(T))
        if JET.JET_AVAILABLE
            rep = JET.report_opt(integrate, (typeof(problem), typeof(method));
                target_modules = (M,))
            @test isempty(JET.get_reports(rep))
        end
    end

    @testset "Harmonic recurrence accuracy, K = 1, cache sync, and 0 B _vm_step!: $T" for T in (
        Float32, Float64)
        # Direct `sincos(m * k * x)` reference implementation of one symmetric step.
        function direct_step!(s, h)
            R = eltype(s.x)
            K = length(s.Ac)
            half = h / 2
            function flow_E!(τ)
                for p in eachindex(s.x)
                    Ex = zero(R)
                    Ey = s.Ey0
                    xp = s.x[p]
                    for m in 1:K
                        sm, cm = sincos(m * s.k * xp)
                        Ex += s.Exc[m] * cm + s.Exs[m] * sm
                        Ey += s.Eyc[m] * cm + s.Eys[m] * sm
                    end
                    s.vx[p] += τ * Ex
                    s.vy[p] += τ * Ey
                end
                s.A0 -= τ * s.Ey0
                for m in 1:K
                    s.Ac[m] -= τ * s.Eyc[m]
                    s.As[m] -= τ * s.Eys[m]
                end
            end
            function flow_B!(τ)
                for m in 1:K
                    km2 = (m * s.k)^2
                    s.Eyc[m] += τ * km2 * s.Ac[m]
                    s.Eys[m] += τ * km2 * s.As[m]
                end
            end
            function flow_py!(τ)
                fill!(s.cbuf, zero(R))
                fill!(s.sbuf, zero(R))
                j0 = zero(R)
                for p in eachindex(s.x)
                    wy = s.w[p] * s.vy[p]
                    j0 += wy
                    Bz = zero(R)
                    xp = s.x[p]
                    for m in 1:K
                        km = m * s.k
                        sm, cm = sincos(km * xp)
                        Bz += km * (s.As[m] * cm - s.Ac[m] * sm)
                        s.cbuf[m] += wy * cm
                        s.sbuf[m] += wy * sm
                    end
                    s.vx[p] += τ * s.vy[p] * Bz
                end
                s.Ey0 -= τ * j0 / s.L
                jscale = 2 * τ / s.L
                for m in 1:K
                    s.Eyc[m] -= jscale * s.cbuf[m]
                    s.Eys[m] -= jscale * s.sbuf[m]
                end
            end
            function flow_px!(τ)
                fill!(s.cbuf, zero(R))
                fill!(s.sbuf, zero(R))
                for p in eachindex(s.x)
                    xo = s.x[p]
                    xn = xo + τ * s.vx[p]
                    Ay_old = s.A0
                    Ay_new = s.A0
                    for m in 1:K
                        km = m * s.k
                        so, co = sincos(km * xo)
                        sn, cn = sincos(km * xn)
                        Ay_old += s.Ac[m] * co + s.As[m] * so
                        Ay_new += s.Ac[m] * cn + s.As[m] * sn
                        s.cbuf[m] += s.w[p] * (sn - so) / km
                        s.sbuf[m] += s.w[p] * (co - cn) / km
                    end
                    s.vy[p] += Ay_old - Ay_new
                    s.x[p] = mod(xn, s.L)
                end
                escale = 2 / s.L
                for m in 1:K
                    s.Exc[m] -= escale * s.cbuf[m]
                    s.Exs[m] -= escale * s.sbuf[m]
                end
            end
            flow_E!(half)
            flow_B!(half)
            flow_py!(half)
            flow_px!(h)
            flow_py!(half)
            flow_B!(half)
            flow_E!(half)
            return nothing
        end

        # Compare multi-step trajectories and invariants against direct `sincos(m * k * x)` for
        # minimal K = 1 and multi-harmonic K = 8 (well inside stability limit h * K * k < 2).
        for K in (1, 8)
            kval = K == 1 ? T(1.25) : T(0.7)
            h = T(0.1)
            problem = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(0.5)), timestep = h,
                k = kval, beta0 = T(2.0e-2))
            method = VlasovMaxwellSplitting(; nmodes = K, nx = 4, nv = 4)
            s = M._vm_setup(problem, method)
            s_ref = deepcopy(s)
            for _ in 1:5
                @test M._vm_step!(s, h) === true
                direct_step!(s_ref, h)
            end
            # Error source: the recurrence rounds harmonic m at most 3(m - 1)/2 eps from a
            # correctly rounded `sincos`, and the reference's own phase `m k x` rounds by m π eps
            # (`k L = 2π`), so a K-term field sum differs by at most about 5K eps on its coefficient
            # scale. Four field evaluations per step and five steps add up to about 100K eps. The
            # literal 32K eps sits below that worst case and above the measured maximum: 4e-4 eps
            # at K = 1 and 5.4 eps (Float32) and 1.4 eps (Float64) at K = 8.
            tol = 32 * K * eps(T)
            @test all(isapprox.(s.x, s_ref.x; rtol = tol, atol = tol * s.L))
            @test all(isapprox.(s.vx, s_ref.vx; rtol = tol,
                atol = tol * max(one(T), maximum(abs, s_ref.vx))))
            @test all(isapprox.(s.vy, s_ref.vy; rtol = tol,
                atol = tol * max(one(T), maximum(abs, s_ref.vy))))
            for fname in (:Ac, :As, :Eyc, :Eys, :Exc, :Exs)
                a = getfield(s, fname)
                b = getfield(s_ref, fname)
                @test eltype(a) === T
                @test all(isapprox.(a, b; rtol = tol,
                    atol = tol * max(one(T), maximum(abs, b))))
            end
            Ekin, EEx, EEy, EBz, g, py = M._vm_diagnostics(s)
            @test Ekin isa T && EEx isa T && EEy isa T && EBz isa T && g isa T && py isa T
            r_int = integrate(problem, method)
            assert_no_upcast(r_int, T)
            @test maximum(r_int.gauss_residual) <= gauss_bound(r_int, problem, method)
            @test maximum(r_int.py_residual) <= py_bound(r_int, problem, method)
            @test relative_drift(r_int.total_energy) < 1.0e-3
        end

        # Direct mutation of `s.x` after `_vm_setup` must stay transparent to trig caching.
        problem_mut = VlasovMaxwell1D2VProblem(;
            timespan = (T(0), T(1)), timestep = T(0.1),
            k = T(0.7))
        s_mut = M._vm_setup(problem_mut, VlasovMaxwellSplitting(; nmodes = 4, nx = 2, nv = 2))
        rng = Xoshiro(99)
        s_mut.x .= s_mut.L .* rand(rng, length(s_mut.x))
        M._vm_solve_gauss!(s_mut)
        @test M._vm_gauss_residual(s_mut) <= 32 * 4 * eps(T)
        # Verify the solved Ex modes against direct `sincos(m * k * s_mut.x[p])` (not the cache).
        for m in 1:4
            km = m * s_mut.k
            rhoc = zero(T)
            rhos = zero(T)
            for p in eachindex(s_mut.x)
                sm, cm = sincos(km * s_mut.x[p])
                rhoc += s_mut.w[p] * cm
                rhos += s_mut.w[p] * sm
            end
            scale = 2 / s_mut.L
            @test isapprox(s_mut.Exc[m], -scale * rhos / km; rtol = 32 * eps(T),
                atol = 32 * eps(T))
            @test isapprox(s_mut.Exs[m], scale * rhoc / km; rtol = 32 * eps(T),
                atol = 32 * eps(T))
        end

        # Warm `@allocated == 0` on `_vm_step!` through a concrete function barrier.
        alloc_step(f::F, st::S, dt::D) where {F, S, D} = (f(st, dt); @allocated f(st, dt))
        alloc_ctrl(f::F, v::V) where {F, V} = (f(v); @allocated f(v))
        if Base.JLOptions().check_bounds != 1
            prob_a = VlasovMaxwell1D2VProblem(; timespan = (T(0), T(1)), timestep = T(0.1))
            s_a = M._vm_setup(prob_a, VlasovMaxwellSplitting(; nmodes = 6, nx = 8, nv = 8))
            @test alloc_ctrl(collect, s_a.x) > 0
            @test alloc_step(M._vm_step!, s_a, T(0.1)) == 0
        end
    end

    @testset "diagnostics_every for VlasovMaxwellSplitting: $T" for T in (Float32, Float64)
        hist_fields = (:times, :kinetic_energy, :Ex_energy, :Ey_energy, :Bz_energy,
            :total_energy, :gauss_residual, :py_residual)
        method = VlasovMaxwellSplitting(; nmodes = 3, nx = 4, nv = 4)
        for nsteps in (1, 4, 5)
            h = T(0.1)
            prob = VlasovMaxwell1D2VProblem(; timespan = (zero(T), nsteps * h),
                timestep = h, k = T(0.7), beta0 = T(0.05))
            r_def = integrate(prob, method)
            r1 = @inferred integrate(prob, method; diagnostics_every = 1)
            assert_no_upcast(r1, T)
            for f in hist_fields
                @test getfield(r1, f) == getfield(r_def, f)
                @test length(getfield(r1, f)) == nsteps + 1
            end

            r0 = @inferred integrate(prob, method; diagnostics_every = 0)
            assert_no_upcast(r0, T)
            for f in hist_fields
                v = getfield(r0, f)
                @test v isa Vector{T}
                @test isempty(v)
            end
            @test r0.positions == r1.positions
            @test r0.velocities == r1.velocities
            @test r0.weights == r1.weights

            for k in (2, Int32(2), 100)
                rk = @inferred integrate(prob, method; diagnostics_every = k)
                assert_no_upcast(rk, T)
                ki = Int(k)
                expected_idx = [1; [n + 1 for n in 1:nsteps if n % ki == 0 || n == nsteps]]
                for f in hist_fields
                    v = getfield(rk, f)
                    @test v isa Vector{T}
                    @test length(v) == length(expected_idx)
                    @test v == getfield(r1, f)[expected_idx]
                end
                @test rk.positions == r1.positions
                @test rk.velocities == r1.velocities
                @test rk.weights == r1.weights
            end
        end

        prob_g = VlasovMaxwell1D2VProblem(; timespan = (zero(T), T(0.5)),
            timestep = T(0.1), k = T(0.7))
        @test_throws r"^ArgumentError: diagnostics_every must be ≥ 0, got -1$" integrate(
            prob_g, method; diagnostics_every = -1)
        @test_throws r"^ArgumentError: diagnostics_every must be ≥ 0, got " integrate(
            prob_g, method; diagnostics_every = typemin(Int))
        @test_throws r"^ArgumentError: diagnostics_every must be an integer, not a Bool, got true$" integrate(
            prob_g, method; diagnostics_every = true)
        @test_throws r"^ArgumentError: diagnostics_every must be an integer, not a Bool, got false$" integrate(
            prob_g, method; diagnostics_every = false)
        @test_throws Regex(
            "^ArgumentError: diagnostics_every must be ≤ typemax\\(Int\\), got $(typemax(UInt64))\$") integrate(
            prob_g, method; diagnostics_every = typemax(UInt64))
        @test_throws r"^ArgumentError: diagnostics_every must be ≤ typemax\(Int\)," integrate(
            prob_g, method; diagnostics_every = Int128(typemax(Int)) + 1)
        @test_throws r"^ArgumentError: diagnostics_every must be ≤ typemax\(Int\)," integrate(
            prob_g, method; diagnostics_every = BigInt(typemax(Int)) + 1)
        r_big = @inferred integrate(prob_g, method; diagnostics_every = BigInt(typemax(Int)))
        r_ref_g = integrate(prob_g, method; diagnostics_every = 1)
        @test r_big.times isa Vector{T}
        @test r_big.times == [r_ref_g.times[1], r_ref_g.times[end]]
        @test r_big.positions == r_ref_g.positions
        @test r_big.velocities == r_ref_g.velocities
        @test r_big.weights == r_ref_g.weights

        # Verify `_vm_diagnostics` is skipped on non-diagnostic steps via the internal diagnostics seam.
        for (k, expected_calls) in ((0, 0), (1, 6), (2, 4), (100, 2))
            calls = Ref(0)
            rc = M._vm_integrate(prob_g, method; diagnostics_every = k,
                diagnostics = s -> (calls[] += 1; M._vm_diagnostics(s)))
            @test calls[] == expected_calls
            @test length(rc.times) == expected_calls
            @test rc.positions == r_ref_g.positions
            @test rc.velocities == r_ref_g.velocities
            @test rc.weights == r_ref_g.weights
        end

        if JET.JET_AVAILABLE
            rep = JET.report_opt(
                (p, m) -> integrate(p, m; diagnostics_every = 2),
                (typeof(prob_g), typeof(method));
                target_modules = (M,))
            @test isempty(JET.get_reports(rep))
        end
    end
end
