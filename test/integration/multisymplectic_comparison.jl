using CairoMakie
using ForwardDiff: Dual
using GeometricBase: GeometricBase, ntime
using GeometricIntegratorsBase: GeometricIntegrator, nlsolution
using MultisymplecticIntegrators
using SimpleSplines: Periodic
using Test

import MultisymplecticIntegrators.Diagnostics as Diagnostics

include("../helpers/testsetup.jl")

struct ZeroBasedMSVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedMSVec) = size(v.data)
Base.axes(v::ZeroBasedMSVec) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedMSVec, i::Int) = v.data[i + 1]

struct FakeMSSolution{TT, ZT}
    t::TT
    z::ZT
    nt::Int
end
GeometricBase.ntime(s::FakeMSSolution) = s.nt

# Independent periodic central-difference energy and momentum oracles (not calling energy_error
# or momentum_error).
function independent_periodic_energy_momentum(problem::MultisymplecticPDEProblem{T},
        z_vec::AbstractVector{T}) where {T}
    grid = xgrid(problem)
    N = length(grid)
    n = state_dim(problem)
    Δx = (xspan(problem)[2] - xspan(problem)[1]) / T(N)
    inv_2dx = inv(T(2) * Δx)
    Z = reshape(z_vec, N, n)
    H = zero(T)
    P = zero(T)
    zj = Vector{T}(undef, n)
    zxj = Vector{T}(undef, n)
    for j in 1:N
        jp = j == N ? 1 : j + 1
        jm = j == 1 ? N : j - 1
        for k in 1:n
            zj[k] = Z[j, k]
            zxj[k] = (Z[jp, k] - Z[jm, k]) * inv_2dx
        end
        S_val = problem.hamiltonian(zj, problem.params)
        H += Δx * (convert(T, S_val) - (zj' * problem.L * zxj) / T(2))
        P += Δx * ((zj' * problem.K * zxj) / T(2))
    end
    return H, P
end

@testset "Multisymplectic comparison, diagnostics, and benchmark harness" begin
    @testset "Diagnostics in Float64, Float32, and BigFloat (smoke)" begin
        for T in (Float64, Float32)
            # Non-unit wave speed and amplitudes (D12).
            w_params = (c = T(0.7), A1 = T(0.6), A2 = T(0.25), B1 = T(0.4), B2 = T(-0.15),
                l = T(1.3))
            p_w = Wave.multisymplectic_problem(; T = T, params = w_params,
                timespan = (zero(T), T(0.2)), timestep = T(0.05), xstep = T(1.3) / 16)
            p_sg = SineGordon.multisymplectic_problem(; T = T,
                params = (c = T(3.2), velocity = T(0.2)),
                timespan = (zero(T), T(0.2)), timestep = T(0.05), xstep = one(T) / 16)
            pvw_params = (c = T(0.7), m = T(0.4), β = T(1.3), a = T(0.6), k = 2)
            p_pvw = PeriodicVectorWave.multisymplectic_problem(;
                T = T, params = pvw_params,
                timespan = (zero(T), T(0.2)), timestep = T(0.05), xstep = 2 * T(π) / 16)

            for method in (BoxScheme(), EulerBoxScheme(), GaussLegendreMRK(2, 2),
                LobattoIIIAIIIBMRK(2, 2))
                for (prob, has_exact, has_noether) in (
                    (p_w, true, false),
                    (p_sg, false, false),
                    (p_pvw, true, true)
                )
                    res = integrate(prob, method)
                    @test all(res.stats.converged)

                    # solution_data
                    t, x, u = solution_data(prob, res)
                    assert_no_upcast((t, x, u...), T)
                    nx = length(xgrid(prob))
                    nt = ntime(res.solution)
                    @test length(t) == nt + 1
                    @test length(x) == nx
                    @test length(u) == prob.D
                    for d in 1:prob.D
                        @test size(u[d]) == (nt + 1, nx)
                        off = (d - 1) * nx
                        for step in 0:nt
                            @test u[d][step + 1, :] ==
                                  res.solution.z[step][(off + 1):(off + nx)]
                        end
                    end

                    # solution_error (:field and :all)
                    err_field = solution_error(prob, res)
                    err_all = solution_error(prob, res; components = :all)
                    if has_exact
                        @test err_field isa Vector{T}
                        @test err_all isa Vector{T}
                        assert_no_upcast(err_field, T)
                        assert_no_upcast(err_all, T)
                        @test length(err_field) == nt
                        @test length(err_all) == nt
                        @test all(isfinite, err_field)
                        @test all(isfinite, err_all)
                        @test all(i -> err_all[i] ≥ err_field[i], 1:nt)
                        # Compare against independent direct evaluation of prob.solutions
                        nodes = collect(xgrid(prob))
                        for step in 1:nt
                            exact_z = prob.solutions(res.solution.t[step], nodes, prob.params)
                            num_z = res.solution.z[step]
                            expected_f = maximum(
                                abs(num_z[i] - exact_z[i]) for i in 1:(prob.D * nx))
                            expected_a = maximum(abs(num_z[i] - exact_z[i])
                            for i in eachindex(num_z))
                            @test isapprox(err_field[step], expected_f; rtol = 8 * eps(T))
                            @test isapprox(err_all[step], expected_a; rtol = 8 * eps(T))
                        end
                    else
                        @test err_field === nothing
                        @test err_all === nothing
                    end

                    # energy_error and momentum_error
                    e_err = energy_error(prob, method, res.traces)
                    p_err = momentum_error(prob, method, res.traces)
                    assert_no_upcast(e_err, T)
                    assert_no_upcast(p_err, T)
                    @test length(e_err) == length(res.traces)
                    @test length(p_err) == length(res.traces)
                    @test first(e_err) === zero(T)
                    @test first(p_err) === zero(T)
                    @test all(x -> isfinite(x) && x ≥ zero(T), e_err)
                    @test all(x -> isfinite(x) && x ≥ zero(T), p_err)
                    @test maximum(e_err) < (T === Float64 ? T(0.25) : T(0.5))
                    @test maximum(p_err) < (T === Float64 ? T(0.25) : T(0.5))

                    # noether_charge
                    q = noether_charge(prob, method, res.traces)
                    if has_noether
                        @test q isa Vector{T}
                        assert_no_upcast(q, T)
                        @test length(q) == length(res.traces)
                        ω = PeriodicVectorWave.frequency(prob.params)
                        expected_J = -2 * T(π) * prob.params.a^2 * ω
                        q_rtol = method isa GaussLegendreMRK ? T(1e-2) :
                                 (T === Float64 ? T(1e-12) : T(1e-5))
                        @test all(j -> isapprox(j, expected_J; rtol = q_rtol), q)
                    else
                        @test q === nothing
                    end
                end
            end
        end

        # BigFloat smoke check across all 5 diagnostics
        T = BigFloat
        p_w_big = Wave.multisymplectic_problem(; T = T,
            timespan = (zero(T), T(1) / 10), timestep = T(1) / 20, xstep = one(T) / 8)
        res_w_big = integrate(p_w_big, BoxScheme())
        t_b, x_b, u_b = solution_data(p_w_big, res_w_big)
        assert_no_upcast((t_b, x_b, u_b...), T)
        ef_b = solution_error(p_w_big, res_w_big; components = :field)
        ea_b = solution_error(p_w_big, res_w_big; components = :all)
        ee_b = energy_error(p_w_big, BoxScheme(), res_w_big.traces)
        pe_b = momentum_error(p_w_big, BoxScheme(), res_w_big.traces)
        assert_no_upcast((ef_b, ea_b, ee_b, pe_b), T)
        @test all(isfinite, ef_b)
        @test all(isfinite, ea_b)
        @test all(isfinite, ee_b)
        @test all(isfinite, pe_b)
        @test first(ee_b) == zero(T)
        @test first(pe_b) == zero(T)
        @test noether_charge(p_w_big, BoxScheme(), res_w_big.traces) === nothing

        p_pvw_big = PeriodicVectorWave.multisymplectic_problem(; T = T,
            timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
            xstep = 2 * T(π) / 8)
        res_pvw_big = integrate(p_pvw_big, BoxScheme())
        q_b = noether_charge(p_pvw_big, BoxScheme(), res_pvw_big.traces)
        assert_no_upcast(q_b, T)
        @test all(isfinite, q_b)
        ω_b = PeriodicVectorWave.frequency(p_pvw_big.params)
        @test isapprox(first(q_b), -2 * T(π) * p_pvw_big.params.a^2 * ω_b; rtol = T(1e-2))
    end

    @testset "Exact slice extraction, :field vs :all, and analytic periodic integral oracles (MU1, MU2)" begin
        for T in (Float64, Float32)
            # 1. MU1: distinguish component 1 vs component 2 in solution_data, and :field vs :all
            #    in solution_error on PeriodicVectorWave (D = 2, n = 6).
            pvw_params = (c = T(0.7), m = T(0.4), β = T(1.3), a = T(0.6), k = 2)
            prob = PeriodicVectorWave.multisymplectic_problem(; T = T, params = pvw_params,
                timespan = (zero(T), T(0.1)), timestep = T(0.05), xstep = 2 * T(π) / 16)
            nodes = collect(xgrid(prob))
            nx = length(nodes)
            t0, t1, t2 = zero(T), T(0.05), T(0.1)
            z0 = prob.solutions(t0, nodes, prob.params)
            z1 = copy(prob.solutions(t1, nodes, prob.params))
            z2 = copy(prob.solutions(t2, nodes, prob.params))
            # Perturb u₂ (second primary component) by ε_u and p₂ (aux momentum) by 5 * ε_u.
            ε_u = T(0.03)
            ε_p = T(0.15)
            z1[nx + 4] += ε_u
            z1[3 * nx + 4] += ε_p
            z2[3] -= T(0.02)
            z2[5 * nx + 2] -= T(0.25)
            sol_dict = Dict(0 => z0, 1 => z1, 2 => z2)
            t_dict = Dict(0 => t0, 1 => t1, 2 => t2)
            fake_res = (solution = FakeMSSolution(t_dict, sol_dict, 2),
                traces = [(z = z1,), (z = z2,)])

            t_out, x_out, u_out = solution_data(prob, fake_res)
            assert_no_upcast((t_out, x_out, u_out...), T)
            @test t_out == T[t0, t1, t2]
            @test length(u_out) == 2
            @test u_out[1][2, :] == z1[1:nx]
            @test u_out[2][2, :] == z1[(nx + 1):(2 * nx)]
            @test u_out[1][2, :] != u_out[2][2, :]

            # Early-stopped run stops at length(traces)
            stopped = (solution = fake_res.solution, traces = fake_res.traces[1:1])
            t_s, _, u_s = solution_data(prob, stopped)
            @test length(t_s) == 2
            @test size(u_s[1]) == (2, nx)
            @test size(u_s[2]) == (2, nx)

            ef = solution_error(prob, fake_res; components = :field)
            ea = solution_error(prob, fake_res; components = :all)
            assert_no_upcast((ef, ea), T)
            @test isapprox(ef[1], ε_u; rtol = 16 * eps(T))
            @test isapprox(ea[1], ε_p; rtol = 16 * eps(T))
            @test isapprox(ef[2], T(0.02); rtol = 16 * eps(T))
            @test isapprox(ea[2], T(0.25); rtol = 16 * eps(T))
            @test ea[1] > 4 * ef[1]
            @test ea[2] > 10 * ef[2]

            # Exact Noether charge on exact rotating wave trace (independent analytic formula)
            ω = PeriodicVectorWave.frequency(prob.params)
            expected_J = -2 * T(π) * prob.params.a^2 * ω
            q_exact = noether_charge(prob, BoxScheme(), [(z = z0,)])
            assert_no_upcast(q_exact, T)
            @test isapprox(only(q_exact), expected_J; rtol = 32 * eps(T))

            # 2. MU2: asymmetric periodic states whose boundary values at j = 1 and j = N differ
            #    from interior values and have non-zero z^T L z_x and z^T K z_x so dropping
            #    periodic wrap-around or flipping any sign fails immediately.
            N = nx
            z_a = Vector{T}(undef, 6 * N)
            z_b = Vector{T}(undef, 6 * N)
            for j in 1:N
                θ = nodes[j]
                # Asymmetric multi-harmonic periodic profiles (distinct at j=1 and j=N)
                u1a = T(0.8) * cos(θ) + T(0.35) * sin(2 * θ) + T(0.2) * cos(3 * θ)
                u2a = T(-0.5) * sin(θ) + T(0.4) * cos(2 * θ)
                p1a = T(0.7) * sin(θ) + T(0.25) * cos(2 * θ)
                p2a = T(0.6) * cos(θ) - T(0.3) * sin(2 * θ)
                π1a = T(-0.45) * sin(θ) + T(0.3) * cos(2 * θ)
                π2a = T(0.55) * cos(θ) + T(0.2) * sin(3 * θ)
                z_a[j] = u1a
                z_a[N + j] = u2a
                z_a[2 * N + j] = p1a
                z_a[3 * N + j] = p2a
                z_a[4 * N + j] = π1a
                z_a[5 * N + j] = π2a

                # Second state with altered amplitude & shifted phase so H_b ≠ H_a and P_b ≠ P_a
                z_b[j] = T(1.25) * u1a + T(0.15) * sin(θ)
                z_b[N + j] = T(0.9) * u2a - T(0.2) * cos(θ)
                z_b[2 * N + j] = T(1.3) * p1a + T(0.1) * cos(θ)
                z_b[3 * N + j] = T(0.85) * p2a + T(0.25) * sin(θ)
                z_b[4 * N + j] = T(1.1) * π1a + T(0.3) * sin(2 * θ)
                z_b[5 * N + j] = T(1.2) * π2a - T(0.15) * cos(2 * θ)
            end
            H_a, P_a = independent_periodic_energy_momentum(prob, z_a)
            H_b, P_b = independent_periodic_energy_momentum(prob, z_b)
            @test abs(H_b - H_a) > T(0.1)
            @test abs(P_b - P_a) > T(0.1)

            ee_oracle = energy_error(prob, BoxScheme(), [(z = z_a,), (z = z_b,)])
            pe_oracle = momentum_error(prob, BoxScheme(), [(z = z_a,), (z = z_b,)])
            assert_no_upcast((ee_oracle, pe_oracle), T)
            @test ee_oracle[1] === zero(T)
            @test pe_oracle[1] === zero(T)
            @test isapprox(ee_oracle[2], abs(H_b - H_a) / max(abs(H_a), eps(T));
                rtol = 32 * eps(T))
            @test isapprox(pe_oracle[2], abs(P_b - P_a) / max(abs(P_a), one(T));
                rtol = 32 * eps(T))

            # Plain AbstractVector traces also work, and standing wave with P_1 = 0 uses one(T) floor
            z_zero = zeros(T, 6 * N)
            ee_zero = energy_error(prob, BoxScheme(), [z_zero, z_a])
            pe_zero = momentum_error(prob, BoxScheme(), [z_zero, z_a])
            @test ee_zero[1] === zero(T)
            @test isapprox(ee_zero[2], abs(H_a) / eps(T); rtol = 32 * eps(T))
            @test pe_zero[1] === zero(T)
            @test isapprox(pe_zero[2], abs(P_a); rtol = 32 * eps(T))

            # Momentum scale 0 < |P_1| < 1 still uses the one(T) floor rather than |P_1|
            s_small = sqrt(T(0.25) / abs(P_a))
            z_small = s_small .* z_a
            _, P_small = independent_periodic_energy_momentum(prob, z_small)
            @test zero(T) < abs(P_small) < one(T)
            pe_small = momentum_error(prob, BoxScheme(), [(z = z_small,), (z = z_b,)])
            @test isapprox(pe_small[2], abs(P_b - P_small); rtol = 32 * eps(T))
            @test !isapprox(pe_small[2], abs(P_b - P_small) / abs(P_small); rtol = T(1e-2))

            # Momentum scale > 1 triggers relative denominator |P_1|
            z_big = T(3) .* z_a
            _, P_big = independent_periodic_energy_momentum(prob, z_big)
            @test abs(P_big) > one(T)
            pe_big = momentum_error(prob, BoxScheme(), [(z = z_big,), (z = z_b,)])
            @test isapprox(pe_big[2], abs(P_b - P_big) / abs(P_big); rtol = 32 * eps(T))
        end
    end

    @testset "D10 overflow safety in energy_error, momentum_error, and noether_charge" begin
        zs3 = MultisymplecticIntegrators.Symbolics.variables(:z, 1:3)
        H_lin = MultisymplecticHamiltonian(zs3[1], zs3)
        for T in (Float64, Float32)
            # 1. Opposite-sign finite energies whose difference overflows floatmax(T)
            pw = Wave.multisymplectic_problem(; T = T,
                timespan = (zero(T), T(0.1)), timestep = T(0.05), xstep = one(T) / 8)
            p_lin = MultisymplecticPDEProblem(pw.K, zeros(T, 3, 3), H_lin;
                D = 1, bc = :periodic,
                ics_function = (x, pr) -> zeros(T, length(x), 3),
                timespan = pw.timespan, timestep = pw.timestep,
                xspan = pw.xspan, xstep = pw.xstep)
            z1 = zeros(T, 24)
            z1[1:8] .= floatmax(T) * T(0.7)
            z2 = zeros(T, 24)
            z2[1:8] .= -floatmax(T) * T(0.7)
            ee_opp = energy_error(p_lin, BoxScheme(), [z1, z2])
            assert_no_upcast(ee_opp, T)
            @test ee_opp[1] === zero(T)
            @test isfinite(ee_opp[2]) && isapprox(ee_opp[2], T(2); rtol = 8 * eps(T))

            # Non-finite initial energy (overflow in S(z)) returns NaN throughout, including [1]
            z_huge = zeros(T, 24)
            z_huge[9:16] .= sqrt(floatmax(T)) * T(10)
            ee_nf = energy_error(pw, BoxScheme(), [z_huge, z_huge])
            assert_no_upcast(ee_nf, T)
            @test all(isnan, ee_nf)

            # 2. Opposite-sign finite momenta whose difference overflows floatmax(T)
            xg = collect(xgrid(pw))
            zm1 = zeros(T, 24)
            zm2 = zeros(T, 24)
            amp = sqrt(floatmax(T)) * T(0.5)
            for j in 1:8
                zm1[j] = amp * cos(2 * T(π) * xg[j])
                zm1[8 + j] = amp * sin(2 * T(π) * xg[j])
                zm2[j] = amp * cos(2 * T(π) * xg[j])
                zm2[8 + j] = -amp * sin(2 * T(π) * xg[j])
            end
            pe_opp = momentum_error(pw, BoxScheme(), [zm1, zm2])
            assert_no_upcast(pe_opp, T)
            @test pe_opp[1] === zero(T)
            @test isfinite(pe_opp[2]) && isapprox(pe_opp[2], T(2); rtol = 8 * eps(T))

            # 3. Central periodic difference numerator overflow on finite z with large Δx
            pw_wide = Wave.multisymplectic_problem(; T = T,
                params = (
                    c = one(T), A1 = one(T), A2 = zero(T), B1 = zero(T), B2 = zero(T),
                    l = T(80)),
                timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = (zero(T), T(80)), xstep = T(10))
            z_ov = zeros(T, 24)
            z_ov[1] = floatmax(T) * T(0.7)
            z_ov[3] = -floatmax(T) * T(0.7)
            @test energy_error(pw_wide, BoxScheme(), [z_ov, z_ov]) == zeros(T, 2)
            @test momentum_error(pw_wide, BoxScheme(), [z_ov, z_ov]) == zeros(T, 2)

            # 4. noether_charge intermediate product overflow when Δx * u₁ * p₂ is finite
            p_base = PeriodicVectorWave.multisymplectic_problem(; T = T,
                timespan = (zero(T), T(0.1)), timestep = T(0.05), xstep = 2 * T(π) / 8)
            p_tiny = MultisymplecticPDEProblem(p_base.K, p_base.L, p_base.hamiltonian;
                D = 2, bc = :periodic,
                ics_function = (x, pr) -> copy(p_base.ics),
                timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = (zero(T), T(1e-10)), xstep = T(1e-10) / 8, params = p_base.params)
            big_val = T === Float64 ? T(1e156) : T(1.0f22)
            zq1 = zeros(T, 48)
            zq1[1] = big_val
            zq1[25] = big_val
            expected_q = T((big(p_tiny.xspan[2] - p_tiny.xspan[1]) / 8) *
                           (big(big_val) * big(big_val)))
            q_ov1 = noether_charge(p_tiny, BoxScheme(), [zq1])
            assert_no_upcast(q_ov1, T)
            @test isfinite(q_ov1[1])
            @test isapprox(q_ov1[1], expected_q; rtol = 8 * eps(T))

            zq2 = copy(zq1)
            zq2[9] = big_val
            zq2[17] = big_val
            q_ov2 = noether_charge(p_tiny, BoxScheme(), [zq2])
            assert_no_upcast(q_ov2, T)
            @test isfinite(q_ov2[1]) && q_ov2[1] === zero(T)

            # 5. Disjoint spike, mid-range spike, same-node opposite pair, node-local cancellation,
            #    reverse Δx cancellation, subnormal × floatmax, non-power-of-two 1e±8 with spike,
            #    true overflow, zero state, empty/1-element traces, and NaN/Inf refusal
            p_unit = MultisymplecticPDEProblem(p_base.K, p_base.L, p_base.hamiltonian;
                D = 2, bc = :periodic,
                ics_function = (x, pr) -> copy(p_base.ics),
                timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = (zero(T), T(8)), xstep = one(T), params = p_base.params)
            spike = T === Float64 ? T(1e308) : T(1.0f38)
            small_fac = T === Float64 ? T(1e-20) : T(1.0f-10)
            large_fac = T === Float64 ? T(1e20) : T(1.0f10)

            # Disjoint spike
            z_disj = zeros(T, 48)
            z_disj[1] = spike
            z_disj[2] = small_fac
            z_disj[26] = large_fac
            q_disj = noether_charge(p_unit, BoxScheme(), [z_disj])
            assert_no_upcast(q_disj, T)
            @test isapprox(q_disj[1], one(T); rtol = 8 * eps(T))

            # Mid-range spike
            z_mid = zeros(T, 48)
            z_mid[1] = T === Float64 ? T(1e200) : T(1.0f25)
            z_mid[2] = T === Float64 ? T(1e-130) : T(1.0f-15)
            z_mid[26] = T === Float64 ? T(1e130) : T(1.0f15)
            q_mid = noether_charge(p_unit, BoxScheme(), [z_mid])
            assert_no_upcast(q_mid, T)
            @test isapprox(q_mid[1], one(T); rtol = 8 * eps(T))

            # Same-node opposite pair -> -1
            z_same = zeros(T, 48)
            z_same[1] = spike
            z_same[9] = small_fac
            z_same[17] = large_fac
            q_same = noether_charge(p_unit, BoxScheme(), [z_same])
            assert_no_upcast(q_same, T)
            @test isapprox(q_same[1], -one(T); rtol = 8 * eps(T))

            # Node-local cancellation at node 1 (spike * 1 - spike * 1 = 0) while node 2 gives 1
            z_cancel = zeros(T, 48)
            z_cancel[1] = spike
            z_cancel[25] = one(T)
            z_cancel[9] = spike
            z_cancel[17] = one(T)
            z_cancel[2] = one(T)
            z_cancel[26] = one(T)
            q_cancel = noether_charge(p_unit, BoxScheme(), [z_cancel])
            assert_no_upcast(q_cancel, T)
            @test isapprox(q_cancel[1], one(T); rtol = 8 * eps(T))

            # Reverse Δx cancellation: tiny u*p with huge Δx
            dx_huge = T === Float64 ? T(1e160) : T(1.0f20)
            tiny_fac = T === Float64 ? T(1e-160) : T(1.0f-20)
            p_huge_dx = MultisymplecticPDEProblem(p_base.K, p_base.L, p_base.hamiltonian;
                D = 2, bc = :periodic,
                ics_function = (x, pr) -> copy(p_base.ics),
                timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = (zero(T), T(8) * dx_huge), xstep = dx_huge, params = p_base.params)
            z_tiny = zeros(T, 48)
            z_tiny[1] = tiny_fac
            z_tiny[25] = tiny_fac
            q_rev = noether_charge(p_huge_dx, BoxScheme(), [z_tiny])
            assert_no_upcast(q_rev, T)
            @test isapprox(q_rev[1], tiny_fac; rtol = 8 * eps(T))

            # Subnormal × floatmax both ways (state × state × 1 and state × 1 × subnormal Δx)
            sn = nextfloat(zero(T))
            expected_sn = T(big(sn) * big(floatmax(T)))
            z_sn1 = zeros(T, 48)
            z_sn1[1] = sn
            z_sn1[25] = floatmax(T)
            q_sn1 = noether_charge(p_unit, BoxScheme(), [z_sn1])
            assert_no_upcast(q_sn1, T)
            @test isapprox(q_sn1[1], expected_sn; rtol = 8 * eps(T))

            p_sn_dx = MultisymplecticPDEProblem(p_base.K, p_base.L, p_base.hamiltonian;
                D = 2, bc = :periodic,
                ics_function = (x, pr) -> copy(p_base.ics),
                timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = (zero(T), T(8) * sn), xstep = sn, params = p_base.params)
            z_sn2 = zeros(T, 48)
            z_sn2[1] = floatmax(T)
            z_sn2[25] = one(T)
            q_sn2 = noether_charge(p_sn_dx, BoxScheme(), [z_sn2])
            assert_no_upcast(q_sn2, T)
            @test isapprox(q_sn2[1], expected_sn; rtol = 8 * eps(T))

            # Non-power-of-two 1e±8 with spike: Δx = 1.3, 1.7e-8 * 3.0e8 * 1.3 = 6.63
            p_np2 = MultisymplecticPDEProblem(p_base.K, p_base.L, p_base.hamiltonian;
                D = 2, bc = :periodic,
                ics_function = (x, pr) -> copy(p_base.ics),
                timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = (zero(T), T(8) * T(1.3)), xstep = T(1.3), params = p_base.params)
            z_np2 = zeros(T, 48)
            z_np2[1] = spike
            z_np2[2] = T(1.7e-8)
            z_np2[26] = T(3.0e8)
            q_np2 = noether_charge(p_np2, BoxScheme(), [z_np2])
            assert_no_upcast(q_np2, T)
            @test isapprox(q_np2[1], T(6.63); rtol = 8 * eps(T))

            # True overflow -> Inf
            z_true_ov = zeros(T, 48)
            z_true_ov[1] = floatmax(T)
            z_true_ov[25] = floatmax(T)
            q_true_ov = noether_charge(p_unit, BoxScheme(), [z_true_ov])
            assert_no_upcast(q_true_ov, T)
            @test q_true_ov[1] === T(Inf)

            # Zero state, empty trace, 1-element trace, and NaN/Inf refusal in T
            z_zero_nc = zeros(T, 48)
            q_zero_nc = noether_charge(p_unit, BoxScheme(), [z_zero_nc])
            assert_no_upcast(q_zero_nc, T)
            @test length(q_zero_nc) == 1 && q_zero_nc[1] === zero(T)
            q_emp_nc = noether_charge(p_unit, BoxScheme(), NamedTuple[])
            assert_no_upcast(q_emp_nc, T)
            @test isempty(q_emp_nc)
            z_nan_nc = copy(z_zero_nc)
            z_nan_nc[1] = T(NaN)
            z_inf_nc = copy(z_zero_nc)
            z_inf_nc[1] = T(Inf)
            @test_throws r"^ArgumentError: noether_charge: trace at step 1 contains non-finite" noether_charge(
                p_unit, BoxScheme(), [z_nan_nc])
            @test_throws r"^ArgumentError: noether_charge: trace at step 1 contains non-finite" noether_charge(
                p_unit, BoxScheme(), [z_inf_nc])
        end

        # 6. BigFloat D10 checks for noether_charge, energy_error, and momentum_error
        let T = BigFloat
            p_base_b = PeriodicVectorWave.multisymplectic_problem(; T = T,
                timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                xstep = 2 * T(π) / 8)
            p_b1 = MultisymplecticPDEProblem(p_base_b.K, p_base_b.L, p_base_b.hamiltonian;
                D = 2, bc = :periodic, ics_function = (x, pr) -> copy(p_base_b.ics),
                timespan = p_base_b.timespan, timestep = p_base_b.timestep,
                xspan = (zero(T), T(8) * big"1.3"), xstep = big"1.3",
                params = p_base_b.params)
            zb1 = zeros(T, 48)
            zb1[1] = big"1e1000"
            zb1[2] = big"1e-100"
            zb1[26] = big"1e100"
            qb1 = noether_charge(p_b1, BoxScheme(), [zb1])
            assert_no_upcast(qb1, T)
            @test isapprox(qb1[1], big"1.3"; rtol = 8 * eps(T))

            p_b2 = MultisymplecticPDEProblem(p_base_b.K, p_base_b.L, p_base_b.hamiltonian;
                D = 2, bc = :periodic, ics_function = (x, pr) -> copy(p_base_b.ics),
                timespan = p_base_b.timespan, timestep = p_base_b.timestep,
                xspan = (zero(T), T(8) * big"1e-5000"), xstep = big"1e-5000",
                params = p_base_b.params)
            zb2 = zeros(T, 48)
            zb2[1] = big"1e5000"
            zb2[25] = big"1e5000"
            qb2 = noether_charge(p_b2, BoxScheme(), [zb2])
            assert_no_upcast(qb2, T)
            @test isapprox(qb2[1], big"1e5000"; rtol = 8 * eps(T))

            # BigFloat opposite-sign 1e±1000 energy_error and momentum_error
            pw_b = Wave.multisymplectic_problem(; T = T,
                timespan = (zero(T), T(1) / 10), timestep = T(1) / 20, xstep = one(T) / 8)
            p_lin_b = MultisymplecticPDEProblem(pw_b.K, zeros(T, 3, 3), H_lin;
                D = 1, bc = :periodic,
                ics_function = (x, pr) -> zeros(T, length(x), 3),
                timespan = pw_b.timespan, timestep = pw_b.timestep,
                xspan = pw_b.xspan, xstep = pw_b.xstep)
            ze1 = zeros(T, 24)
            ze1[1:8] .= big"1e1000"
            ze2 = zeros(T, 24)
            ze2[1:8] .= -big"1e1000"
            ee_b = energy_error(p_lin_b, BoxScheme(), [ze1, ze2])
            assert_no_upcast(ee_b, T)
            @test ee_b[1] == zero(T)
            @test isfinite(ee_b[2]) && isapprox(ee_b[2], T(2); rtol = 8 * eps(T))

            xg_b = collect(xgrid(pw_b))
            zm1_b = zeros(T, 24)
            zm2_b = zeros(T, 24)
            amp_b = big"1e500"
            for j in 1:8
                zm1_b[j] = amp_b * cos(2 * T(π) * xg_b[j])
                zm1_b[8 + j] = amp_b * sin(2 * T(π) * xg_b[j])
                zm2_b[j] = amp_b * cos(2 * T(π) * xg_b[j])
                zm2_b[8 + j] = -amp_b * sin(2 * T(π) * xg_b[j])
            end
            pe_b = momentum_error(pw_b, BoxScheme(), [zm1_b, zm2_b])
            assert_no_upcast(pe_b, T)
            @test pe_b[1] == zero(T)
            @test isfinite(pe_b[2]) && isapprox(pe_b[2], T(2); rtol = 8 * eps(T))
        end

        # 7. Finite z with tiny Δx where central difference z_x overflows to ±Inf
        pw_tiny_dx = Wave.multisymplectic_problem(;
            params = (c = 1.0, A1 = 1.0, A2 = 0.0, B1 = 0.0, B2 = 0.0, l = 1e-20),
            xspan = (0.0, 1e-20), xstep = 1e-20 / 8,
            timespan = (0.0, 0.1), timestep = 0.05)
        z_big_zero_e = zeros(Float64, 24)
        z_big_zero_e[1] = 1e300
        z_big_zero_e[3] = -1e300
        ee_tiny_fin = energy_error(pw_tiny_dx, BoxScheme(), [z_big_zero_e, z_big_zero_e])
        pe_tiny_fin = momentum_error(pw_tiny_dx, BoxScheme(), [z_big_zero_e, z_big_zero_e])
        @test ee_tiny_fin == [0.0, 0.0]
        @test pe_tiny_fin == [0.0, 0.0]

        z_big_ov = copy(z_big_zero_e)
        z_big_ov[10] = 1e300
        ee_tiny_ov = energy_error(pw_tiny_dx, BoxScheme(), [z_big_ov, z_big_ov])
        pe_tiny_ov = momentum_error(pw_tiny_dx, BoxScheme(), [z_big_ov, z_big_ov])
        @test length(ee_tiny_ov) == 2 && all(isnan, ee_tiny_ov)
        @test length(pe_tiny_ov) == 2 && all(isnan, pe_tiny_ov)
    end

    @testset "Noether charge symmetry detection on non-canonical or anisotropic problems" begin
        # Non-canonical K (scaled by 2) with D = 2, n = 6 returns nothing
        p_base = PeriodicVectorWave.multisymplectic_problem(;
            timespan = (0.0, 0.1), timestep = 0.05, xstep = 2π / 8)
        p_badK = MultisymplecticPDEProblem(2.0 .* p_base.K, p_base.L, p_base.hamiltonian;
            D = 2, bc = :periodic, ics_function = p_base.ics_function,
            timespan = p_base.timespan, timestep = p_base.timestep,
            xspan = p_base.xspan, xstep = p_base.xstep, params = p_base.params)
        @test noether_charge(p_badK, BoxScheme(), [(z = vec(p_badK.ics),)]) === nothing

        # Negated K (-K) with D = 2, n = 6 returns nothing
        p_negK = MultisymplecticPDEProblem(-p_base.K, p_base.L, p_base.hamiltonian;
            D = 2, bc = :periodic, ics_function = p_base.ics_function,
            timespan = p_base.timespan, timestep = p_base.timestep,
            xspan = p_base.xspan, xstep = p_base.xstep, params = p_base.params)
        @test noether_charge(p_negK, BoxScheme(), [(z = vec(p_negK.ics),)]) === nothing

        # Canonical K with anisotropic L (breaks SO(2) symmetry) returns nothing
        L_aniso = copy(p_base.L)
        L_aniso[1, 5] *= 2.0
        L_aniso[5, 1] *= 2.0
        p_anisoL = MultisymplecticPDEProblem(p_base.K, L_aniso, p_base.hamiltonian;
            D = 2, bc = :periodic, ics_function = p_base.ics_function,
            timespan = p_base.timespan, timestep = p_base.timestep,
            xspan = p_base.xspan, xstep = p_base.xstep, params = p_base.params)
        @test noether_charge(p_anisoL, BoxScheme(), [(z = vec(p_anisoL.ics),)]) === nothing

        # Canonical K & L with anisotropic S(z) (breaks SO(2) symmetry) returns nothing
        z_sym = MultisymplecticIntegrators.Symbolics.variables(:z, 1:6)
        H_aniso = MultisymplecticHamiltonian(
            (z_sym[3]^2 + z_sym[4]^2) / 2 - (z_sym[5]^2 + z_sym[6]^2) / 2 +
            z_sym[1]^2 / 2 + 2 * z_sym[2]^2,
            z_sym)
        p_aniso = MultisymplecticPDEProblem(p_base.K, p_base.L, H_aniso;
            D = 2, bc = :periodic, ics_function = (x, p) -> copy(p_base.ics),
            timespan = p_base.timespan, timestep = p_base.timestep,
            xspan = p_base.xspan, xstep = p_base.xstep)
        @test noether_charge(p_aniso, BoxScheme(), [(z = vec(p_aniso.ics),)]) === nothing

        # C_8-symmetric non-SO(2) Hamiltonian Re((u₁ + i u₂)^8): invariant under π/4 but not SO(2)
        u1s, u2s = z_sym[1], z_sym[2]
        re_u8 = u1s^8 - 28 * u1s^6 * u2s^2 + 70 * u1s^4 * u2s^4 - 28 * u1s^2 * u2s^6 + u2s^8
        H_c8 = MultisymplecticHamiltonian(
            (z_sym[3]^2 + z_sym[4]^2) / 2 - (z_sym[5]^2 + z_sym[6]^2) / 2 + re_u8,
            z_sym)
        p_c8 = MultisymplecticPDEProblem(p_base.K, p_base.L, H_c8;
            D = 2, bc = :periodic, ics_function = (x, p) -> copy(p_base.ics),
            timespan = p_base.timespan, timestep = p_base.timestep,
            xspan = p_base.xspan, xstep = p_base.xstep)
        @test noether_charge(p_c8, BoxScheme(), [(z = vec(p_c8.ics),)]) === nothing

        # Empty traces on canonical periodic problem returns empty Float64[]
        q_empty = noether_charge(p_base, BoxScheme(), NamedTuple[])
        @test q_empty isa Vector{Float64} && isempty(q_empty)

        # Subnormal L symmetry detection (Float64 1e-323 and Float32 nextfloat(0.0f0))
        for (T, sub_val) in ((Float64, 1.0e-323), (Float32, nextfloat(0.0f0)))
            pb = PeriodicVectorWave.multisymplectic_problem(; T = T,
                timespan = (zero(T), T(0.1)), timestep = T(0.05), xstep = 2 * T(π) / 8)
            L_sym_sub = sub_val .* pb.L
            p_sym_sub = MultisymplecticPDEProblem(pb.K, L_sym_sub, pb.hamiltonian;
                D = 2, bc = :periodic, ics_function = (x, pr) -> copy(pb.ics),
                timespan = pb.timespan, timestep = pb.timestep,
                xspan = pb.xspan, xstep = pb.xstep, params = pb.params)
            q_sym_sub = noether_charge(p_sym_sub, BoxScheme(), [zeros(T, 48)])
            @test q_sym_sub isa Vector{T} && length(q_sym_sub) == 1 &&
                  q_sym_sub[1] === zero(T)

            L_asym_sub = copy(L_sym_sub)
            L_asym_sub[1, 5] = zero(T)
            L_asym_sub[5, 1] = zero(T)
            p_asym_sub = MultisymplecticPDEProblem(pb.K, L_asym_sub, pb.hamiltonian;
                D = 2, bc = :periodic, ics_function = (x, pr) -> copy(pb.ics),
                timespan = pb.timespan, timestep = pb.timestep,
                xspan = pb.xspan, xstep = pb.xstep, params = pb.params)
            @test noether_charge(p_asym_sub, BoxScheme(), [zeros(T, 48)]) === nothing
        end

        # Spatially inhomogeneous Hamiltonian: energy_error uses per-node x parameters, and
        # noether_charge detects symmetry breaking away from x = 0 while accepting SO(2)-invariant x(u).
        z_kg = MultisymplecticIntegrators.Symbolics.variables(:z_kg_inh, 1:3)
        x_kg = MultisymplecticIntegrators.Symbolics.variable(:x)
        H_kg_inh = MultisymplecticHamiltonian(
            (z_kg[2]^2 - z_kg[3]^2) / 2 + (5 + 4 * cos(2 * pi * x_kg)) * z_kg[1]^2 / 2,
            z_kg; params = (x = 0.0,))
        K_kg = [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]
        L_kg = [0.0 0.0 -1.0; 0.0 0.0 0.0; 1.0 0.0 0.0]
        ics_kg = (xs, pr) -> hcat(
            sin.(2 * pi .* xs), zeros(length(xs)), -2 * pi .* cos.(2 * pi .* xs))
        p_kg_16 = MultisymplecticPDEProblem(K_kg, L_kg, H_kg_inh;
            D = 1, bc = :periodic, ics_function = ics_kg,
            timespan = (0.0, 0.2), timestep = 0.025, xspan = (0.0, 1.0), xstep = 1 / 16,
            params = (x = 0.0,))
        p_kg_32 = MultisymplecticPDEProblem(K_kg, L_kg, H_kg_inh;
            D = 1, bc = :periodic, ics_function = ics_kg,
            timespan = (0.0, 0.2), timestep = 0.0125, xspan = (0.0, 1.0), xstep = 1 / 32,
            params = (x = 0.0,))
        m_kg = GaussLegendreMRK(2, 2)
        d_kg_16 = maximum(energy_error(p_kg_16, m_kg, integrate(p_kg_16, m_kg).traces))
        d_kg_32 = maximum(energy_error(p_kg_32, m_kg, integrate(p_kg_32, m_kg).traces))
        @test d_kg_32 < d_kg_16 / 3

        z_inh2 = MultisymplecticIntegrators.Symbolics.variables(:z_inh2, 1:6)
        x_inh2 = MultisymplecticIntegrators.Symbolics.variable(:x)
        H_inh_asym = MultisymplecticHamiltonian(
            (z_inh2[3]^2 + z_inh2[4]^2 - z_inh2[5]^2 - z_inh2[6]^2 +
             z_inh2[1]^2 + z_inh2[2]^2) / 2 + sin(x_inh2) * z_inh2[1]^2,
            z_inh2; params = (x = 0.0,))
        p_inh_asym = MultisymplecticPDEProblem(p_base.K, p_base.L, H_inh_asym;
            D = 2, bc = :periodic, ics_function = (xs, pr) -> zeros(length(xs), 6),
            timespan = p_base.timespan, timestep = p_base.timestep,
            xspan = p_base.xspan, xstep = p_base.xstep, params = (x = 0.0,))
        @test noether_charge(p_inh_asym, BoxScheme(), [zeros(48)]) === nothing

        H_inh_sym = MultisymplecticHamiltonian(
            (z_inh2[3]^2 + z_inh2[4]^2 - z_inh2[5]^2 - z_inh2[6]^2 +
             (2 + cos(x_inh2)) * (z_inh2[1]^2 + z_inh2[2]^2)) / 2,
            z_inh2; params = (x = 0.0,))
        p_inh_sym = MultisymplecticPDEProblem(p_base.K, p_base.L, H_inh_sym;
            D = 2, bc = :periodic, ics_function = (xs, pr) -> zeros(length(xs), 6),
            timespan = p_base.timespan, timestep = p_base.timestep,
            xspan = p_base.xspan, xstep = p_base.xstep, params = (x = 0.0,))
        q_inh_sym = noether_charge(p_inh_sym, BoxScheme(), [zeros(48)])
        @test q_inh_sym isa Vector{Float64} && q_inh_sym == [0.0]
    end

    @testset "Strict guards with distinct inputs and anchored regexes (MU6)" begin
        p_w = Wave.multisymplectic_problem(; timespan = (0.0, 0.1), timestep = 0.05,
            xstep = 1 / 8)
        p_w_dir = Wave.multisymplectic_problem(; bc = :dirichlet, timespan = (0.0, 0.1),
            timestep = 0.05, xstep = 1 / 8)
        p_sg = SineGordon.multisymplectic_problem(; timespan = (0.0, 0.1), timestep = 0.05,
            xstep = 1 / 8)
        p_pvw = PeriodicVectorWave.multisymplectic_problem(; timespan = (0.0, 0.1),
            timestep = 0.05, xstep = 2π / 8)
        p_vw_dir = VectorWave.multisymplectic_problem(; bc = :dirichlet,
            timespan = (0.0, 0.1), timestep = 0.05, xstep = 1 / 8)
        res_w = integrate(p_w, BoxScheme())
        ntotal_w = length(xgrid(p_w)) * state_dim(p_w)
        ntotal_pvw = length(xgrid(p_pvw)) * state_dim(p_pvw)

        # solution_error guards
        @test_throws r"^ArgumentError: solution_error: components must be :field or :all" solution_error(
            p_w, res_w; components = :invalid)
        @test_throws r"^ArgumentError: solution_error: components must be :field or :all" solution_error(
            p_sg, integrate(p_sg, BoxScheme()); components = :bogus)

        z_ok = vec(copy(p_w.ics))
        z_short = z_ok[1:(end - 1)]
        z_long = vcat(z_ok, 0.0)
        z_nan = copy(z_ok)
        z_nan[2] = NaN
        z_inf = copy(z_ok)
        z_inf[3] = Inf
        z_off = ZeroBasedMSVec(copy(z_ok))
        z_bool = fill(true, ntotal_w)
        z_dual = [Dual(v, 1.0) for v in z_ok]
        z_cplx = ComplexF64.(z_ok)
        z_str = fill("bad", ntotal_w)
        z_mat = reshape(copy(z_ok), 1, :)

        # Offset result.traces rejected by solution_data and solution_error (D1)
        fake_off_tr = (
            solution = FakeMSSolution(Dict(0 => 0.0, 1 => 0.05),
                Dict(0 => z_ok, 1 => z_ok), 1),
            traces = ZeroBasedMSVec([(z = z_ok,)]))
        @test_throws r"^ArgumentError: offset arrays are not supported" solution_data(
            p_w, fake_off_tr)
        @test_throws r"^ArgumentError: offset arrays are not supported" solution_error(
            p_w, fake_off_tr)

        for (bad_z, err_re) in (
            (z_mat,
            r"^ArgumentError: solution_data: state at step 0 must be an AbstractVector"),
            (z_off, r"^ArgumentError: offset arrays are not supported"),
            (z_short, r"^DimensionMismatch: solution_data: state at step 0 has length"),
            (z_long, r"^DimensionMismatch: solution_data: state at step 0 has length"),
            (z_bool, r"^ArgumentError: solution_data: Bool entries"),
            (z_cplx, r"^ArgumentError: solution_data: expected real numeric entries"),
            (z_str, r"^ArgumentError: solution_data: expected real numeric entries"),
            (z_dual, r"^ArgumentError: solution_data: .*Dual"),
            (z_nan, r"^ArgumentError: solution_data: state at step 0 contains non-finite"),
            (z_inf, r"^ArgumentError: solution_data: state at step 0 contains non-finite")
        )
            fake = (solution = FakeMSSolution(Dict(0 => 0.0), Dict(0 => bad_z), 0),
                traces = NamedTuple[])
            @test_throws err_re solution_data(p_w, fake)
        end
        for (bad_t, err_re) in (
            (true, r"^ArgumentError: solution_data: time at step 0 must not be Bool"),
            (Dual(0.0, 1.0),
            r"^ArgumentError: solution_data: time at step 0 must not be Dual"),
            ("0.0", r"^ArgumentError: solution_data: time at step 0 must be a real number"),
            (NaN, r"^ArgumentError: solution_data: time at step 0 must be finite")
        )
            fake_bad_t = (solution = FakeMSSolution(Dict(0 => bad_t), Dict(0 => z_ok), 0),
                traces = NamedTuple[])
            @test_throws err_re solution_data(p_w, fake_bad_t)
        end

        for (bad_z, err_re) in (
            (z_mat,
            r"^ArgumentError: solution_error: state at step 1 must be an AbstractVector"),
            (z_off, r"^ArgumentError: offset arrays are not supported"),
            (z_short, r"^DimensionMismatch: solution_error: state at step 1 has length"),
            (z_long, r"^DimensionMismatch: solution_error: state at step 1 has length"),
            (z_bool, r"^ArgumentError: solution_error: Bool entries"),
            (z_cplx, r"^ArgumentError: solution_error: expected real numeric entries"),
            (z_str, r"^ArgumentError: solution_error: expected real numeric entries"),
            (z_dual, r"^ArgumentError: solution_error: .*Dual"),
            (z_nan, r"^ArgumentError: solution_error: state at step 1 contains non-finite"),
            (z_inf, r"^ArgumentError: solution_error: state at step 1 contains non-finite")
        )
            fake = (
                solution = FakeMSSolution(Dict(0 => 0.0, 1 => 0.05),
                    Dict(0 => z_ok, 1 => bad_z), 1),
                traces = [(z = z_ok,)])
            @test_throws err_re solution_error(p_w, fake)
        end
        for (bad_t, err_re) in (
            (false, r"^ArgumentError: solution_error: time at step 1 must not be Bool"),
            (Dual(0.05, 1.0),
            r"^ArgumentError: solution_error: time at step 1 must not be Dual"),
            (0.05 + 1.0im,
            r"^ArgumentError: solution_error: time at step 1 must be a real number"),
            (Inf, r"^ArgumentError: solution_error: time at step 1 must be finite")
        )
            fake_se_t = (
                solution = FakeMSSolution(Dict(0 => 0.0, 1 => bad_t),
                    Dict(0 => z_ok, 1 => z_ok), 1),
                traces = [(z = z_ok,)])
            @test_throws err_re solution_error(p_w, fake_se_t)
        end

        # Float64(1e40) overflow on conversion into Float32 (both state/trace and time)
        p_w32 = Wave.multisymplectic_problem(; T = Float32, timespan = (0.0f0, 0.1f0),
            timestep = 0.05f0, xstep = 1.0f0 / 8)
        z32_ok = vec(copy(p_w32.ics))
        z_ov32 = fill(0.0, length(z32_ok))
        z_ov32[1] = 1.0e40
        @test_throws r"^ArgumentError: solution_data: state at step 0 contains non-finite" solution_data(
            p_w32,
            (solution = FakeMSSolution(Dict(0 => 0.0f0), Dict(0 => z_ov32), 0),
                traces = NamedTuple[]))
        @test_throws r"^ArgumentError: solution_data: time at step 0 must be finite" solution_data(
            p_w32,
            (solution = FakeMSSolution(Dict(0 => 1.0e40), Dict(0 => z32_ok), 0),
                traces = NamedTuple[]))
        @test_throws r"^ArgumentError: solution_error: time at step 1 must be finite" solution_error(
            p_w32,
            (
                solution = FakeMSSolution(Dict(0 => 0.0f0, 1 => 1.0e40),
                    Dict(0 => z32_ok, 1 => z32_ok), 1),
                traces = [(z = z32_ok,)]))
        @test_throws r"^ArgumentError: energy_error: trace at step 1 contains non-finite" energy_error(
            p_w32, BoxScheme(), [(z = z_ov32,)])
        @test_throws r"^ArgumentError: momentum_error: trace at step 1 contains non-finite" momentum_error(
            p_w32, BoxScheme(), [(z = z_ov32,)])

        # D > state_dim(problem) refused by solution_data and solution_error
        p_bad_D = MultisymplecticPDEProblem(p_w.K, p_w.L, p_w.hamiltonian;
            D = 4, bc = :periodic, ics_function = (x, p) -> copy(p_w.ics),
            solutions = p_w.solutions, timespan = p_w.timespan, timestep = p_w.timestep,
            xspan = p_w.xspan, xstep = p_w.xstep, params = p_w.params)
        fake_bad_D = (
            solution = FakeMSSolution(Dict(0 => 0.0, 1 => 0.05),
                Dict(0 => z_ok, 1 => z_ok), 1),
            traces = [(z = z_ok,)])
        @test_throws r"^ArgumentError: solution_data: problem\.D \(4\) exceeds state_dim \(3\)" solution_data(
            p_bad_D, fake_bad_D)
        @test_throws r"^ArgumentError: solution_error: problem\.D \(4\) exceeds state_dim \(3\)" solution_error(
            p_bad_D, fake_bad_D)

        # energy_error & momentum_error guards (distinct inputs per guard)
        for (fn, name) in ((energy_error, "energy_error"),
            (momentum_error, "momentum_error"))
            @test_throws Regex("^ArgumentError: $(name): only periodic MultisymplecticPDEProblem") fn(
                p_w_dir, BoxScheme(), [(z = vec(copy(p_w_dir.ics)),)])
            @test_throws Regex("^ArgumentError: $(name): traces must be non-empty") fn(
                p_w, BoxScheme(), NamedTuple[])
            @test_throws r"^ArgumentError: offset arrays are not supported" fn(
                p_w, BoxScheme(), ZeroBasedMSVec([(z = z_ok,)]))
            @test_throws Regex("^ArgumentError: $(name): trace at step 1 is nothing") fn(
                p_w, BoxScheme(), [nothing])
            @test_throws Regex("^ArgumentError: $(name): trace at step 1 must carry field z") fn(
                p_w, BoxScheme(), [(a = z_ok,)])
            @test_throws Regex("^ArgumentError: $(name): trace at step 1 must be an AbstractVector or NamedTuple") fn(
                p_w, BoxScheme(), [42])
            @test_throws Regex("^ArgumentError: $(name): trace at step 1 must be an AbstractVector") fn(
                p_w, BoxScheme(), [(z = z_mat,)])
            @test_throws Regex("^ArgumentError: $(name): trace at step 2 is nothing") fn(
                p_w, BoxScheme(), Any[(z = z_ok,), nothing])
            @test_throws Regex("^ArgumentError: $(name): trace at step 2 contains non-finite") fn(
                p_w, BoxScheme(), [(z = z_ok,), (z = z_nan,)])
            @test_throws r"^ArgumentError: offset arrays are not supported" fn(
                p_w, BoxScheme(), [(z = z_off,)])
            @test_throws Regex("^DimensionMismatch: $(name): trace at step 1 has length") fn(
                p_w, BoxScheme(), [(z = z_short,)])
            @test_throws Regex("^DimensionMismatch: $(name): trace at step 1 has length") fn(
                p_w, BoxScheme(), [(z = z_long,)])
            @test_throws Regex("^ArgumentError: $(name): Bool entries") fn(
                p_w, BoxScheme(), [(z = z_bool,)])
            @test_throws Regex("^ArgumentError: $(name): expected real numeric entries") fn(
                p_w, BoxScheme(), [(z = z_cplx,)])
            @test_throws Regex("^ArgumentError: $(name): expected real numeric entries") fn(
                p_w, BoxScheme(), [(z = z_str,)])
            @test_throws Regex("^ArgumentError: $(name): .*Dual") fn(
                p_w, BoxScheme(), [(z = z_dual,)])
            @test_throws Regex("^ArgumentError: $(name): trace at step 1 contains non-finite") fn(
                p_w, BoxScheme(), [(z = z_nan,)])
            @test_throws Regex("^ArgumentError: $(name): trace at step 1 contains non-finite") fn(
                p_w, BoxScheme(), [(z = z_inf,)])
        end

        # noether_charge guards on canonical D = 2, n = 6 problem
        z_pvw_ok = vec(copy(p_pvw.ics))
        z_pvw_short = z_pvw_ok[1:(end - 1)]
        z_pvw_nan = copy(z_pvw_ok)
        z_pvw_nan[5] = NaN
        z_pvw_inf = copy(z_pvw_ok)
        z_pvw_inf[7] = -Inf
        z_pvw_off = ZeroBasedMSVec(copy(z_pvw_ok))
        z_pvw_bool = fill(false, ntotal_pvw)
        z_pvw_dual = [Dual(v, 1.0) for v in z_pvw_ok]
        @test_throws r"^ArgumentError: noether_charge: only periodic MultisymplecticPDEProblem" noether_charge(
            p_vw_dir, BoxScheme(), [(z = vec(copy(p_vw_dir.ics)),)])
        @test_throws r"^ArgumentError: offset arrays are not supported" noether_charge(
            p_pvw, BoxScheme(), ZeroBasedMSVec([(z = z_pvw_ok,)]))
        @test_throws r"^ArgumentError: noether_charge: trace at step 1 is nothing" noether_charge(
            p_pvw, BoxScheme(), [nothing])
        @test_throws r"^ArgumentError: noether_charge: trace at step 1 must carry field z" noether_charge(
            p_pvw, BoxScheme(), [(a = z_pvw_ok,)])
        @test_throws r"^ArgumentError: offset arrays are not supported" noether_charge(
            p_pvw, BoxScheme(), [(z = z_pvw_off,)])
        @test_throws r"^DimensionMismatch: noether_charge: trace at step 1 has length" noether_charge(
            p_pvw, BoxScheme(), [(z = z_pvw_short,)])
        @test_throws r"^ArgumentError: noether_charge: Bool entries" noether_charge(
            p_pvw, BoxScheme(), [(z = z_pvw_bool,)])
        @test_throws r"^ArgumentError: noether_charge: .*Dual" noether_charge(
            p_pvw, BoxScheme(), [(z = z_pvw_dual,)])
        @test_throws r"^ArgumentError: noether_charge: trace at step 1 contains non-finite" noether_charge(
            p_pvw, BoxScheme(), [(z = z_pvw_nan,)])
        @test_throws r"^ArgumentError: noether_charge: trace at step 1 contains non-finite" noether_charge(
            p_pvw, BoxScheme(), [(z = z_pvw_inf,)])
    end

    @testset "Benchmark harness, registry, and multisymplectic_model.jl (MU4, MU5)" begin
        # Include the scripts harness into an isolated module to test auto-discovery and registry.
        harness = Core.eval(@__MODULE__, :(module $(gensym(:M4ScriptsHarness)) end))
        Base.include(harness, joinpath(@__DIR__, "..", "..", "scripts", "archives.jl"))
        Base.include(harness, joinpath(@__DIR__, "..", "..", "scripts", "experiments.jl"))
        Base.include(harness, joinpath(@__DIR__, "..", "..", "scripts", "benchmark.jl"))
        scripts_dir = joinpath(@__DIR__, "..", "..", "scripts")
        for file in sort(filter(endswith("_model.jl"), readdir(scripts_dir)))
            Base.include(harness, joinpath(scripts_dir, file))
        end

        @test harness.matrix_problem_label(:periodic_vector_wave) == "PeriodicVectorWave"
        @test harness.MATRIX_PROBLEMS.periodic_vector_wave === PeriodicVectorWave

        # Registry presence, tag discipline (NEVER :smoke), and global stem uniqueness (MU5)
        @test haskey(harness.FAMILIES, :multisymplectic_matrix)
        @test haskey(harness.FAMILIES, :multisymplectic)
        @test harness.default_entry(:multisymplectic).stem == "wave-multisymplectic-pareto"

        all_rows = harness.select_rows()
        @test allunique(r.entry.stem for r in all_rows)
        ms_rows = harness.select_rows(tag = :multisymplectic)
        @test length(ms_rows) == length(harness.family_entries(:multisymplectic_matrix))
        @test !isempty(ms_rows)
        @test all(r -> r.entry.tag === :multisymplectic, ms_rows)
        smoke_rows = harness.select_rows(tag = :smoke)
        @test all(r -> r.family !== :multisymplectic_matrix, smoke_rows)

        # Every row builds a valid GeometricIntegrator cleanly
        expected_methods = Set((:ms_box, :ms_euler_box, :ms_gauss_22, :ms_lobatto_22,
            :ms_lobatto_33, :ms_bspline, :ms_lagrangian_box))
        @test Set(r.entry.method for r in ms_rows) == expected_methods
        @test Set(r.entry.problem for r in ms_rows) ==
              Set((:wave, :sine_gordon, :periodic_vector_wave))
        for r in ms_rows
            prob = harness.multisymplectic_matrix_problem(r.entry)
            meth = harness.multisymplectic_matrix_method(r.entry)
            int = GeometricIntegrator(prob, meth)
            @test int isa GeometricIntegrator
            if prob isa MultisymplecticPDEProblem
                @test harness.row_cost(meth, prob) == length(nlsolution(int))
                @test harness.row_cost(meth, prob) > 0
            end
        end

        # Execute representative rows across all 7 methods and 3 problems (N = 16, plus N = 32
        # for SineGordon reference attachment including ms_gauss_22, and Wave box-vs-B-spline).
        selected_stems = Set([
            "wave-ms_box-n16-h0.05",
            "wave-ms_box-n32-h0.025",
            "wave-ms_euler_box-n16-h0.05",
            "wave-ms_gauss_22-n16-h0.05",
            "wave-ms_lobatto_22-n16-h0.05",
            "wave-ms_lobatto_33-n16-h0.05",
            "wave-ms_bspline-n16-h0.05",
            "wave-ms_bspline-n32-h0.025",
            "wave-ms_lagrangian_box-n16-h0.05",
            "sine_gordon-ms_box-n16-h0.025",
            "sine_gordon-ms_box-n32-h0.0125",
            "sine_gordon-ms_gauss_22-n16-h0.025",
            "sine_gordon-ms_gauss_22-n32-h0.0125",
            "sine_gordon-ms_bspline-n16-h0.025",
            "sine_gordon-ms_bspline-n32-h0.0125",
            "periodic_vector_wave-ms_box-n16-h0.05",
            "periodic_vector_wave-ms_gauss_22-n16-h0.05",
            "periodic_vector_wave-ms_bspline-n16-h0.05",
            "periodic_vector_wave-ms_lagrangian_box-n16-h0.05"
        ])
        run_map = Dict{String, Dict{String, Any}}()
        for r in ms_rows
            r.entry.stem in selected_stems || continue
            data = r.benchmark(r.entry)
            harness.benchmark_archive(r.entry.stem, data)
            data["stem"] = r.entry.stem
            run_map[r.entry.stem] = data
            @test data["status"] === :ok
            @test data["steps"] == ntime(harness.multisymplectic_matrix_problem(r.entry))
            @test all(isfinite, data["energy_drift"])
            @test first(data["energy_drift"]) == 0
            @test all(>(0), data["cost"])
            prob = harness.multisymplectic_matrix_problem(r.entry)
            if prob isa MultisymplecticPDEProblem
                @test haskey(data, "momentum_drift")
                @test length(data["momentum_drift"]) == data["steps"]
                @test first(data["momentum_drift"]) == 0
                @test all(isfinite, data["momentum_drift"])
                @test haskey(data, "multisymplectic_residual")
                @test isfinite(data["multisymplectic_residual"])
                @test data["multisymplectic_residual"] < 1e-9
            end
        end
        @test length(run_map) == length(selected_stems)

        # Single-step MultisymplecticPDEProblem run archives NaN for multisymplectic_residual
        p_one = Wave.multisymplectic_problem(; timespan = (0.0, 0.05), timestep = 0.05,
            xstep = 1 / 16)
        entry_one = (stem = "wave-ms_box-one-step", label = "wave, 1 step",
            method = :ms_box, problem = :wave, problem_label = "Wave",
            tag = :multisymplectic, resolution = (N = 16, timestep = 0.05),
            parameters = (scheme = :ms_box,))
        data_one = harness.benchmark_run(p_one, BoxScheme(), entry_one)
        @test data_one["steps"] == 1
        @test isnan(data_one["multisymplectic_residual"])

        # Unconverged MultisymplecticPDEProblem run with kept >= 2 still computes
        # multisymplectic_residual when the residual solve succeeds (gated on kept >= 2, not :ok).
        p_unconv = SineGordon.multisymplectic_problem(; timespan = (0.0, 0.1),
            timestep = 0.05, xstep = 1 / 16)
        entry_unconv = (stem = "sg-unconv-box", label = "sg unconv box",
            method = :ms_box, problem = :sine_gordon, problem_label = "SineGordon",
            tag = :multisymplectic, resolution = (N = 16, timestep = 0.05),
            parameters = (scheme = :ms_box,),
            solver = (max_iterations = 1, f_reltol = 1e-14))
        data_unconv = harness.benchmark_run(p_unconv, BoxScheme(), entry_unconv)
        @test data_unconv["steps"] == 2
        @test data_unconv["status"] === :unconverged
        @test isfinite(data_unconv["multisymplectic_residual"])
        @test data_unconv["multisymplectic_residual"] < 1e-9

        # _benchmark_ms_residual fail-closed allowlist: rethrow non-solver errors, return NaN on
        # SingularException and the two MRK base nonlinear step failure prefixes
        pw_res = Wave.multisymplectic_problem(;
            timespan = (0.0, 0.1), timestep = 0.05, xstep = 1 / 16)
        @test_throws r"^DimensionMismatch: multisymplectic_residual: .*has length 1, expected " harness._benchmark_ms_residual(
            pw_res, EulerBoxScheme(), [(z = zeros(1),), (z = zeros(1),)])
        pw_dir = Wave.multisymplectic_problem(; bc = :dirichlet,
            timespan = (0.0, 0.1), timestep = 0.05, xstep = 1 / 8)
        z_dir = vec(copy(pw_dir.ics))
        @test_throws r"^ArgumentError: multisymplectic_residual on MultisymplecticPDEProblem requires bc === :periodic" harness._benchmark_ms_residual(
            pw_dir, BoxScheme(), [(z = z_dir,), (z = z_dir,)])
        res_mrk_ok = integrate(pw_res, GaussLegendreMRK(2, 2))
        bad_t_traces = [
            res_mrk_ok.traces[1],
            (z = res_mrk_ok.traces[2].z, a = res_mrk_ok.traces[2].a, t = 0.99)
        ]
        @test_throws r"^ArgumentError: multisymplectic_residual: step timestamps .* are inconsistent with timestep" harness._benchmark_ms_residual(
            pw_res, GaussLegendreMRK(2, 2), bad_t_traces)

        # Failing MRK benchmark_run (base nonlinear step has no real root -> MAXITERS) returns NaN
        H_noroot = let u = MultisymplecticIntegrators.Symbolics.variable(:uq_nr_cmp),
            p_nr = MultisymplecticIntegrators.Symbolics.variable(:pq_nr_cmp)

            MultisymplecticHamiltonian(p_nr^2 / 2 - u^3 / 3 - 100 * u, [u, p_nr])
        end
        p_mrk_fail = MultisymplecticPDEProblem(
            [0.0 -1.0; 1.0 0.0], zeros(2, 2), H_noroot;
            D = 1, bc = :periodic, ics_function = (xs, pr) -> zeros(length(xs), 2),
            timespan = (0.0, 4.0), timestep = 2.0, xspan = (0.0, 1.0), xstep = 0.5)
        entry_mrk_fail = (stem = "noroot-unconv-mrk", label = "noroot unconv mrk",
            method = :ms_gauss_11, problem = :noroot, problem_label = "NoRoot",
            tag = :multisymplectic, resolution = (N = 2, timestep = 2.0),
            parameters = (scheme = :ms_gauss_11,))
        @test_throws r"^ArgumentError: multisymplectic_residual: base nonlinear step failed to converge \(status MAXITERS" multisymplectic_residual(
            p_mrk_fail, GaussLegendreMRK(1, 1), [(; a = zeros(4)), (; a = zeros(4))],
            (; a = ones(4)), (; a = collect(1.0:4.0)))
        data_mrk_fail = harness.benchmark_run(
            p_mrk_fail, GaussLegendreMRK(1, 1), entry_mrk_fail)
        @test data_mrk_fail["steps"] == 2
        @test data_mrk_fail["status"] === :unconverged
        @test isnan(data_mrk_fail["multisymplectic_residual"])

        # Converging full-rank-K MRK run (ndyn == N * state_dim): benchmark_run names the tangents
        # `(; a = ...)` and `_benchmark_ms_residual` on `(; z = ...)`-only traces names them
        # `(; z = ...)`, avoiding the plain-vector ambiguity error in `multisymplectic_residual`.
        H_fr = let u = MultisymplecticIntegrators.Symbolics.variable(:uq_fr_cmp),
            p_fr = MultisymplecticIntegrators.Symbolics.variable(:pq_fr_cmp)

            MultisymplecticHamiltonian(
                0.7 * p_fr^2 / 2 + 1.3 * u^2 / 2 + 0.25 * u^4 / 4, [u, p_fr])
        end
        p_mrk_ok = MultisymplecticPDEProblem(
            [0.0 -1.0; 1.0 0.0], [0.0 0.3; -0.3 0.0], H_fr;
            D = 1, bc = :periodic,
            ics_function = (xs, pr) -> hcat(0.4 .* sin.(2π .* xs), 0.3 .* cos.(2π .* xs)),
            timespan = (0.0, 0.2), timestep = 0.05, xspan = (0.0, 1.0), xstep = 0.25)
        entry_mrk_ok = (stem = "fullrank-ok-mrk", label = "fullrank ok mrk",
            method = :ms_gauss_11, problem = :fullrank, problem_label = "FullRank",
            tag = :multisymplectic, resolution = (N = 4, timestep = 0.05),
            parameters = (scheme = :ms_gauss_11,))
        data_mrk_ok = harness.benchmark_run(
            p_mrk_ok, GaussLegendreMRK(1, 1), entry_mrk_ok)
        @test data_mrk_ok["steps"] == 4
        @test data_mrk_ok["status"] === :ok
        @test isfinite(data_mrk_ok["multisymplectic_residual"])
        @test data_mrk_ok["multisymplectic_residual"] < 1e-9
        res_mrk_fr = integrate(p_mrk_ok, GaussLegendreMRK(1, 1))
        z_only_fr_traces = [(; z = tr.z) for tr in res_mrk_fr.traces]
        @test_throws r"^ArgumentError: multisymplectic_residual: plain vector " multisymplectic_residual(
            p_mrk_ok, GaussLegendreMRK(1, 1), z_only_fr_traces,
            ones(8), collect(1.0:8.0))
        res_mrk_fr_z = harness._benchmark_ms_residual(
            p_mrk_ok, GaussLegendreMRK(1, 1), z_only_fr_traces)
        @test isfinite(res_mrk_fr_z)
        @test res_mrk_fr_z < 1e-9

        # _benchmark_ms_residual accepts plain AbstractVector traces (matching _ms_traces_finite)
        res_w_box = integrate(pw_res, BoxScheme())
        vec_traces = [tr.z for tr in res_w_box.traces]
        @test isfinite(harness._benchmark_ms_residual(pw_res, BoxScheme(), vec_traces))
        @test harness._benchmark_ms_residual(pw_res, BoxScheme(), vec_traces) < 1e-9

        # MRK base nonlinear step failed with status NONFINITE -> NaN
        p_sg_nf = SineGordon.multisymplectic_problem(;
            timespan = (0.0, 0.05), timestep = 0.025, xstep = 1 / 8)
        res_sg_nf = integrate(p_sg_nf, GaussLegendreMRK(2, 2))
        nf_mrk_traces = [
            (z = fill(1e307, length(res_sg_nf.traces[1].z)),
                a = fill(1e307, length(res_sg_nf.traces[1].a)), t = 0.025),
            (z = fill(1e307, length(res_sg_nf.traces[1].z)),
                a = fill(1e307, length(res_sg_nf.traces[1].a)), t = 0.05)
        ]
        @test isnan(harness._benchmark_ms_residual(
            p_sg_nf, GaussLegendreMRK(2, 2), nf_mrk_traces))

        # SingularException in BoxScheme tangent linear solve -> NaN
        zs_sing = MultisymplecticIntegrators.Symbolics.variables(:z, 1:3)
        H_zero = MultisymplecticHamiltonian(0 * zs_sing[1], zs_sing)
        p_sing = MultisymplecticPDEProblem(pw_res.K, pw_res.L, H_zero;
            D = 1, bc = :periodic,
            ics_function = (x, pr) -> zeros(length(x), 3),
            timespan = pw_res.timespan, timestep = pw_res.timestep,
            xspan = pw_res.xspan, xstep = 1 / 8)
        z_sing = zeros(24)
        @test isnan(harness._benchmark_ms_residual(
            p_sing, BoxScheme(), [(z = z_sing,), (z = z_sing,)]))

        # _ms_traces_finite checks .z, .a, and .t (scalar and vector)
        @test harness._ms_traces_finite([(z = [1.0], a = [2.0], t = 0.05)])
        @test !harness._ms_traces_finite([(z = [1.0], a = [NaN], t = 0.05)])
        @test !harness._ms_traces_finite([(z = [1.0], a = [2.0], t = NaN)])
        @test !harness._ms_traces_finite([(z = [1.0], a = [2.0], t = [0.05, Inf])])

        # benchmark_run !finite_traces on Float32: preserves finite solution_data and uses T(NaN),
        # and returns empty t, x, u when run.solution is non-finite in z or t
        Base.eval(harness,
            quote
                struct _FakeNonFiniteMSMethod <: SpaceTimeMethod
                    sol_mode::Symbol
                end
                function drive_steps(problem::MultisymplecticPDEProblem{T},
                        m::_FakeNonFiniteMSMethod;
                        solver_keywords = (;)) where {T <: AbstractFloat}
                    z0 = vec(copy(problem.ics))
                    z1 = copy(z0)
                    t0 = zero(T)
                    t1 = T(0.05)
                    if m.sol_mode === :nan_z
                        z1[1] = T(NaN)
                    elseif m.sol_mode === :nan_t
                        t1 = T(NaN)
                    end
                    sol = $(FakeMSSolution)(
                        Dict(0 => t0, 1 => t1), Dict(0 => z0, 1 => z1), 1)
                    tr = (z = copy(z1), a = T[T(NaN)], t = t1)
                    return (; solution = sol, traces = [tr],
                        stats = (iterations = [1], residuals = [0.0],
                            initial_residuals = [0.0], converged = [true]),
                        wall = Float64[], status = :ok, exception = nothing,
                        message = nothing, failed_at_step = 0, cost = length(z0))
                end
            end)
        p_w32_b = Wave.multisymplectic_problem(; T = Float32,
            timespan = (0.0f0, 0.05f0), timestep = 0.05f0, xstep = 1.0f0 / 8)
        entry_f32 = (stem = "wave-f32-nf", label = "wave f32 nf",
            method = :ms_gauss_22, problem = :wave, problem_label = "Wave",
            tag = :multisymplectic, resolution = (N = 8, timestep = 0.05f0),
            parameters = (scheme = :ms_gauss_22,))
        data_f32_ok_sol = Base.invokelatest(harness.benchmark_run, p_w32_b,
            Base.invokelatest(harness._FakeNonFiniteMSMethod, :finite), entry_f32)
        @test data_f32_ok_sol["status"] === :ok
        @test data_f32_ok_sol["steps"] == 1
        @test !isempty(data_f32_ok_sol["t"]) && eltype(data_f32_ok_sol["t"]) === Float32
        @test !isempty(data_f32_ok_sol["x"]) && eltype(data_f32_ok_sol["x"]) === Float32
        @test size(data_f32_ok_sol["u"][1]) == (2, 8)
        @test length(data_f32_ok_sol["energy_drift"]) == 1
        @test length(data_f32_ok_sol["momentum_drift"]) == 1
        @test eltype(data_f32_ok_sol["energy_drift"]) === Float32
        @test eltype(data_f32_ok_sol["momentum_drift"]) === Float32
        @test all(isnan, data_f32_ok_sol["energy_drift"])
        @test all(isnan, data_f32_ok_sol["momentum_drift"])
        @test isnan(data_f32_ok_sol["multisymplectic_residual"])

        data_f32_nan_z = Base.invokelatest(harness.benchmark_run, p_w32_b,
            Base.invokelatest(harness._FakeNonFiniteMSMethod, :nan_z), entry_f32)
        @test data_f32_nan_z["status"] === :ok
        @test data_f32_nan_z["steps"] == 1
        @test isempty(data_f32_nan_z["t"]) && isempty(data_f32_nan_z["x"]) &&
              data_f32_nan_z["u"] == [Float64[]]
        @test length(data_f32_nan_z["energy_drift"]) == 1
        @test length(data_f32_nan_z["momentum_drift"]) == 1
        @test eltype(data_f32_nan_z["energy_drift"]) === Float32
        @test eltype(data_f32_nan_z["momentum_drift"]) === Float32
        @test all(isnan, data_f32_nan_z["energy_drift"])
        @test all(isnan, data_f32_nan_z["momentum_drift"])
        @test length(data_f32_nan_z["error"]) == 1 && all(isnan, data_f32_nan_z["error"])
        @test eltype(data_f32_nan_z["error"]) === Float32

        # Downstream consumers handle !finite_solution archives (kept > 0, empty t/x/u) safely
        data_f32_nan_z_named = merge(data_f32_nan_z, Dict("stem" => "wave-f32-nf"))
        @test harness.final_time(data_f32_nan_z_named) === nothing
        tables_nf = harness.benchmark_tables([data_f32_nan_z_named]; records = ())
        @test haskey(tables_nf, "Wave-no-step")
        data_sg_nf = merge(copy(data_f32_nan_z),
            Dict("stem" => "sg-nf", "problem" => "SineGordon", "method" => "ms_gauss_22",
                "error_kind" => "reference"))
        sg_ok_copy = deepcopy(run_map["sine_gordon-ms_gauss_22-n16-h0.025"])
        changed_nf = harness.attach_references!([data_sg_nf, sg_ok_copy])
        @test length(changed_nf) == 2
        @test data_sg_nf["reference_stem"] == sg_ok_copy["stem"]
        @test length(data_sg_nf["error"]) == 1 && all(isnan, data_sg_nf["error"])

        data_f32_nan_t = Base.invokelatest(harness.benchmark_run, p_w32_b,
            Base.invokelatest(harness._FakeNonFiniteMSMethod, :nan_t), entry_f32)
        @test data_f32_nan_t["status"] === :ok
        @test data_f32_nan_t["steps"] == 1
        @test isempty(data_f32_nan_t["t"]) && isempty(data_f32_nan_t["x"]) &&
              data_f32_nan_t["u"] == [Float64[]]
        @test length(data_f32_nan_t["error"]) == 1 && all(isnan, data_f32_nan_t["error"])

        # Reference attachment on SineGordon (MU4), including ms_gauss_22
        runs_vec = collect(values(run_map))
        changed = harness.attach_references!(runs_vec)
        @test !isempty(changed)
        for mname in ("ms_box", "ms_gauss_22", "ms_bspline")
            coarse_stem = "sine_gordon-$(mname)-n16-h0.025"
            fine_stem = "sine_gordon-$(mname)-n32-h0.0125"
            @test run_map[fine_stem]["reference_stem"] == fine_stem
            @test all(isnan, run_map[fine_stem]["error"])
            @test run_map[coarse_stem]["reference_stem"] == fine_stem
            @test all(e -> isfinite(e) && e > 0, run_map[coarse_stem]["error"])
        end

        # Tables format one per problem and final time
        tables = harness.benchmark_tables(runs_vec; records = ())
        @test haskey(tables, "Wave-t0.2")
        @test haskey(tables, "SineGordon-t0.2")
        @test haskey(tables, "PeriodicVectorWave-t0.2")
        @test occursin("wave-ms_box-n16-h0.05", tables["Wave-t0.2"])
        @test occursin("periodic_vector_wave-ms_gauss_22-n16-h0.05",
            tables["PeriodicVectorWave-t0.2"])

        # BoxScheme (MultisymplecticPDEProblem) vs SpaceTimeGalerkin (TensorBSplineAnsatz):
        # distinct discretisations that both converge.
        u_box_16 = run_map["wave-ms_box-n16-h0.05"]["u"][1]
        u_bsp_16 = run_map["wave-ms_bspline-n16-h0.05"]["u"][1][:, 1:16]
        @test maximum(abs, u_box_16 .- u_bsp_16) > 1e-5
        @test last(run_map["wave-ms_box-n32-h0.025"]["error"]) <
              last(run_map["wave-ms_box-n16-h0.05"]["error"])
        @test last(run_map["wave-ms_bspline-n32-h0.025"]["error"]) <
              last(run_map["wave-ms_bspline-n16-h0.05"]["error"])

        # Figure archives from :multisymplectic family render to non-empty PDFs via Diagnostics.figures
        fig_dir = mktempdir()
        try
            ms_entries = harness.family_entries(:multisymplectic)
            kinds_seen = Set{String}()
            for entry in ms_entries
                arch = harness.family_run(:multisymplectic)(entry)
                arch["stem"] = entry.stem
                push!(kinds_seen, arch["kind"])
                fig = Diagnostics.figures(arch)
                @test fig isa Figure
                pdf_path = joinpath(fig_dir, entry.stem * ".pdf")
                save(pdf_path, fig)
                @test isfile(pdf_path) && filesize(pdf_path) > 0
            end
            @test kinds_seen == Set(("solution", "energy", "pareto"))
        finally
            rm(fig_dir; recursive = true, force = true)
        end
    end
end
