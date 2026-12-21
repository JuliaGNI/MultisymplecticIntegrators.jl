#!/usr/bin/env julia
# Verify local multisymplectic conservation laws, covariant Legendre-transform
# equivalence against independent hand-written (u, v, w) formulations, and
# wrong-sign negative controls for first-order multisymplectic PDEs:
#
#     K z_t + L z_x = ∇_z S(z),    Kᵀ = -K,    Lᵀ = -L.
#
# References:
# - T. J. Bridges (1997), DOI 10.1017/S0305004196001429
# - S. Reich (2000), "Multi-Symplectic Runge–Kutta Collocation Methods for
#   Hamiltonian Wave Equations", Journal of Computational Physics,
#   DOI 10.1006/jcph.1999.6372
# - T. J. Bridges & S. Reich (2001), "Multi-symplectic integrators: numerical
#   schemes for Hamiltonian PDEs that conserve symplecticity", Physics Letters A,
#   DOI 10.1016/S0375-9601(01)00294-8
# - B. E. Moore & S. Reich (2003), "Multi-symplectic integration methods for
#   Hamiltonian PDEs", Future Generation Computer Systems,
#   DOI 10.1016/S0167-739X(02)00166-8

using ForwardDiff
using LinearAlgebra: norm
using MultisymplecticIntegrators

function check_true(cond::Bool, msg::AbstractString)
    cond || error("VERIFICATION FAILED: " * msg)
    return nothing
end

function _sg_kink_z(t, x, c, vel)
    γ = inv(sqrt(one(c) - c * vel^2))
    ξ = γ * (x - vel * t)
    eξ = exp(ξ)
    sech_term = 2 * eξ / (one(ξ) + eξ^2)
    u = 4 * atan(eξ)
    ut = -2 * γ * vel * sech_term
    ux = 2 * γ * sech_term
    return [u, c * ut, -ux]
end

function _pvw_z(t, x, c, m, β, a, k)
    ω = sqrt(c^2 * k^2 + m^2 + β * a^2)
    φ = k * x - ω * t
    sφ, cφ = sin(φ), cos(φ)
    u1, u2 = a * cφ, a * sφ
    v1, v2 = a * ω * sφ, -a * ω * cφ
    w1, w2 = -a * k * sφ, a * k * cφ
    return [u1, u2, v1, v2, -c^2 * w1, -c^2 * w2]
end

function verify_local_laws(::Type{T}) where {T <: AbstractFloat}
    pw = (c = T(0.7), A1 = T(0.8), A2 = T(0.3), B1 = T(0.5), B2 = T(0.2), l = T(1.7))
    wp = Wave.multisymplectic_problem(;
        T = T, bc = :periodic, params = pw, xspan = (zero(T), pw.l), xstep = pw.l / 32)
    wd = Wave.multisymplectic_problem(;
        T = T, bc = :dirichlet, params = pw, xspan = (zero(T), pw.l), xstep = pw.l / 16)
    sgd = SineGordon.multisymplectic_problem(; T = T, bc = :dirichlet, xstep = T(0.125))
    pvw = PeriodicVectorWave.multisymplectic_problem(; T = T, xstep = 2 * T(π) / 32)

    pw_u = merge(pw, (A1 = one(T), A2 = zero(T), B1 = zero(T), B2 = zero(T)))
    pw_v = merge(pw, (A1 = zero(T), A2 = T(0.5), B1 = one(T), B2 = zero(T)))
    U_wp = (t, x, pr) -> wp.solutions(t, x, pw_u)
    V_wp = (t, x, pr) -> wp.solutions(t, x, pw_v)
    U_wd = (t, x, pr) -> wd.solutions(t, x, pw_u)
    V_wd = (t, x, pr) -> wd.solutions(t, x, pw_v)

    U_sg = (t, x, pr) -> ForwardDiff.derivative(
        ξ -> _sg_kink_z(t, ξ, pr.c, pr.velocity), x)
    V_sg = (t, x, pr) -> ForwardDiff.derivative(
        vel -> _sg_kink_z(t, x, pr.c, vel), pr.velocity)

    U_pvw = (t, x, pr) -> ForwardDiff.derivative(
        a -> _pvw_z(t, x, pr.c, pr.m, pr.β, a, pr.k), pr.a)
    V_pvw = (t, x, pr) -> ForwardDiff.derivative(
        ξ -> _pvw_z(t, ξ, pr.c, pr.m, pr.β, pr.a, pr.k), x)

    cases = [
        ("Wave periodic", wp, U_wp, V_wp, T(0.43), T(0.61)),
        ("Wave Dirichlet", wd, U_wd, V_wd, T(0.43), T(0.61)),
        ("SineGordon kink", sgd, U_sg, V_sg, T(0.35), T(0.47)),
        ("PeriodicVectorWave", pvw, U_pvw, V_pvw, T(0.51), T(1.17))
    ]

    for (label, prob, U_fn, V_fn, t_pt, x_pt) in cases
        pr = prob.params
        res = local_conservation_residuals(
            prob, prob.solutions, t_pt, x_pt; U_fn = U_fn, V_fn = V_fn)
        z = prob.solutions(t_pt, x_pt, pr)
        zt = ForwardDiff.derivative(τ -> prob.solutions(τ, x_pt, pr), t_pt)
        zx = ForwardDiff.derivative(ξ -> prob.solutions(t_pt, ξ, pr), x_pt)
        U = U_fn(t_pt, x_pt, pr)
        Ut = ForwardDiff.derivative(τ -> U_fn(τ, x_pt, pr), t_pt)
        Ux = ForwardDiff.derivative(ξ -> U_fn(t_pt, ξ, pr), x_pt)
        V = V_fn(t_pt, x_pt, pr)
        Vt = ForwardDiff.derivative(τ -> V_fn(τ, x_pt, pr), t_pt)
        Vx = ForwardDiff.derivative(ξ -> V_fn(t_pt, ξ, pr), x_pt)

        E_val = multisymplectic_energy_density(prob, z, zx)
        F_val = multisymplectic_energy_flux(prob, z, zt)
        I_val = multisymplectic_momentum_density(prob, z, zx)
        G_val = multisymplectic_momentum_flux(prob, z, zt)
        tf = multisymplectic_two_forms(prob, U, V)

        scale_e = max(one(T), abs(E_val), abs(F_val), norm(zt, Inf) * norm(zx, Inf))
        scale_m = max(one(T), abs(I_val), abs(G_val), norm(zt, Inf) * norm(zx, Inf))
        scale_s = max(one(T), abs(tf.ω), abs(tf.κ),
            norm(Ut, Inf) * norm(V, Inf) + norm(U, Inf) * norm(Vt, Inf),
            norm(Ux, Inf) * norm(V, Inf) + norm(U, Inf) * norm(Vx, Inf))

        bound_e = 64 * eps(T) * scale_e
        bound_m = 64 * eps(T) * scale_m
        bound_s = 64 * eps(T) * scale_s

        check_true(abs(res.energy) ≤ bound_e,
            "$label ($T): energy residual $(res.energy) > $bound_e")
        check_true(abs(res.momentum) ≤ bound_m,
            "$label ($T): momentum residual $(res.momentum) > $bound_m")
        check_true(abs(res.symplectic) ≤ bound_s,
            "$label ($T): symplectic residual $(res.symplectic) > $bound_s")
    end

    # Periodic spatial integral of E vs. Lagrangian total energy ∫ (v ⋅ ∂L/∂v - L) dx
    t_int = T(0.37)
    xg = collect(xgrid(pvw))
    dx = step(xgrid(pvw))
    lag_pvw = PeriodicVectorWave.problem(; T = T, xstep = 2 * T(π) / 32)
    E_ms = zero(T)
    E_lag = zero(T)
    for xi in xg
        z = pvw.solutions(t_int, xi, pvw.params)
        zx = ForwardDiff.derivative(ξ -> pvw.solutions(t_int, ξ, pvw.params), xi)
        E_ms += dx * multisymplectic_energy_density(pvw, z, zx)
        u_l = lag_pvw.solutions.u(t_int, xi, lag_pvw.params)
        v_l = lag_pvw.solutions.v(t_int, xi, lag_pvw.params)
        w_l = lag_pvw.solutions.w(t_int, xi, lag_pvw.params)
        E_lag += dx * energy_density(lag_pvw.density, u_l, v_l, w_l, lag_pvw.params)
    end
    check_true(isapprox(E_ms, E_lag; rtol = 64 * eps(T), atol = 64 * eps(T)),
        "PeriodicVectorWave ($T): periodic ∫E dx = $E_ms != Lagrangian energy $E_lag")
    return nothing
end

function verify_legendre_equivalence(::Type{T}) where {T <: AbstractFloat}
    # Compare converted (u, p, π) PDE against hand-written (u, v, w) Euler-Lagrange oracle
    # 1. Wave with mass and quartic coupling
    c_w, m_w, β_w = T(0.7), T(0.5), T(0.3)
    lt_w = covariant_legendre_transform(
        Wave.density(; params = (c = c_w,), m = m_w, β = β_w), 1)
    u0, v0, w0 = T(0.35), T(-0.8), T(0.6)
    p0, π0 = v0, -c_w^2 * w0
    z_w = T[u0, p0, π0]
    S_hand = (v0^2 - c_w^2 * w0^2) / 2 + m_w^2 * u0^2 / 2 + β_w * u0^4 / 4
    g_hand = T[m_w ^ 2 * u0 + β_w * u0 ^ 3, v0, w0]
    check_true(
        isapprox(lt_w.hamiltonian(z_w, (c = c_w,)), S_hand;
            rtol = 8 * eps(T), atol = 8 * eps(T)),
        "Wave ($T): Legendre S mismatch")
    check_true(
        isapprox(gradient_S(lt_w.hamiltonian, z_w, (c = c_w,)), g_hand;
            rtol = 8 * eps(T), atol = 8 * eps(T)),
        "Wave ($T): Legendre ∇S mismatch")

    # 2. SineGordon
    c_sg = T(4.0)
    lt_sg = covariant_legendre_transform(SineGordon.density(; params = (c = c_sg,)), 1)
    p_sg, π_sg = c_sg * v0, -w0
    z_sg = T[u0, p_sg, π_sg]
    S_sg_hand = (c_sg * v0^2 - w0^2) / 2 + one(T) - cos(u0)
    g_sg_hand = T[sin(u0), v0, w0]
    check_true(
        isapprox(lt_sg.hamiltonian(z_sg, (c = c_sg,)), S_sg_hand;
            rtol = 8 * eps(T), atol = 8 * eps(T)),
        "SineGordon ($T): Legendre S mismatch")
    check_true(
        isapprox(gradient_S(lt_sg.hamiltonian, z_sg, (c = c_sg,)), g_sg_hand;
            rtol = 8 * eps(T), atol = 8 * eps(T)),
        "SineGordon ($T): Legendre ∇S mismatch")

    # 3. Coupled VectorWave D = 2
    c_v, m_v, β_v = T(0.6), T(0.4), T(0.7)
    lt_v = covariant_legendre_transform(
        VectorWave.vector_density(; params = (c = c_v,), D = 2, m = m_v, β = β_v))
    u1, u2 = T(0.3), T(-0.5)
    v1, v2 = T(0.7), T(-0.4)
    w1, w2 = T(-0.2), T(0.9)
    z_v = T[u1, u2, v1, v2, -c_v ^ 2 * w1, -c_v ^ 2 * w2]
    r2 = u1^2 + u2^2
    S_v_hand = (v1^2 + v2^2 - c_v^2 * (w1^2 + w2^2)) / 2 + m_v^2 * r2 / 2 + β_v * r2^2 / 4
    g_v_hand = T[m_v ^ 2 * u1 + β_v * r2 * u1, m_v ^ 2 * u2 + β_v * r2 * u2, v1, v2, w1, w2]
    check_true(
        isapprox(lt_v.hamiltonian(z_v, (c = c_v,)), S_v_hand;
            rtol = 8 * eps(T), atol = 8 * eps(T)),
        "VectorWave ($T): Legendre S mismatch")
    check_true(
        isapprox(gradient_S(lt_v.hamiltonian, z_v, (c = c_v,)), g_v_hand;
            rtol = 8 * eps(T), atol = 8 * eps(T)),
        "VectorWave ($T): Legendre ∇S mismatch")
    return nothing
end

function verify_wrong_sign_controls()
    pw = (c = 0.7, A1 = 0.8, A2 = 0.3, B1 = 0.5, B2 = 0.2, l = 1.7)
    wp = Wave.multisymplectic_problem(;
        bc = :periodic, params = pw, xspan = (0.0, pw.l), xstep = pw.l / 32)
    sgd = SineGordon.multisymplectic_problem(; bc = :dirichlet, xstep = 0.125)

    for (label, prob, t_pt, x_pt) in (
        ("Wave periodic", wp, 0.43, 0.61), ("SineGordon kink", sgd, 0.35, 0.47))
        pr = prob.params
        zx_of = (τ, ξ) -> ForwardDiff.derivative(s -> prob.solutions(τ, s, pr), ξ)
        zt_of = (τ, ξ) -> ForwardDiff.derivative(s -> prob.solutions(s, ξ, pr), τ)

        dE_dt = ForwardDiff.derivative(
            τ -> multisymplectic_energy_density(
                prob, prob.solutions(τ, x_pt, pr), zx_of(τ, x_pt)), t_pt)
        dF_dx = ForwardDiff.derivative(
            ξ -> multisymplectic_energy_flux(
                prob, prob.solutions(t_pt, ξ, pr), zt_of(t_pt, ξ)), x_pt)
        check_true(abs(dE_dt - dF_dx) > 1e-1,
            "$label: energy wrong-sign control did not fail strongly: $(abs(dE_dt - dF_dx))")

        dI_dt = ForwardDiff.derivative(
            τ -> multisymplectic_momentum_density(
                prob, prob.solutions(τ, x_pt, pr), zx_of(τ, x_pt)), t_pt)
        dG_dx = ForwardDiff.derivative(
            ξ -> multisymplectic_momentum_flux(
                prob, prob.solutions(t_pt, ξ, pr), zt_of(t_pt, ξ)), x_pt)
        check_true(abs(dI_dt - dG_dx) > 1e-1,
            "$label: momentum wrong-sign control did not fail strongly: $(abs(dI_dt - dG_dx))")

        # Wrong-sign E = S(z) + 1/2 zᵀ L z_x (MU9 control)
        dE_bad_dt = ForwardDiff.derivative(
            τ -> begin
                z = prob.solutions(τ, x_pt, pr)
                zx = zx_of(τ, x_pt)
                prob.hamiltonian(z, pr) + (z' * prob.L * zx) / 2
            end, t_pt)
        check_true(abs(dE_bad_dt + dF_dx) > 1e-1,
            "$label: energy-density sign-flip control did not fail strongly: $(abs(dE_bad_dt + dF_dx))")
    end

    pw_u = merge(pw, (A1 = 1.0, A2 = 0.0, B1 = 0.0, B2 = 0.0))
    pw_v = merge(pw, (A1 = 0.0, A2 = 0.5, B1 = 1.0, B2 = 0.0))
    U_wp = (t, x, p) -> wp.solutions(t, x, pw_u)
    V_wp = (t, x, p) -> wp.solutions(t, x, pw_v)
    dω_dt = ForwardDiff.derivative(
        τ -> multisymplectic_two_forms(
            wp, U_wp(τ, 0.61, wp.params), V_wp(τ, 0.61, wp.params)).ω, 0.43)
    dκ_dx = ForwardDiff.derivative(
        ξ -> multisymplectic_two_forms(
            wp, U_wp(0.43, ξ, wp.params), V_wp(0.43, ξ, wp.params)).κ, 0.61)
    check_true(abs(dω_dt - dκ_dx) > 1e-1,
        "Symplectic wrong-sign control did not fail strongly: $(abs(dω_dt - dκ_dx))")
    return nothing
end

function main()
    for T in (Float64, Float32, BigFloat)
        verify_local_laws(T)
        verify_legendre_equivalence(T)
    end
    verify_wrong_sign_controls()
    println("VERIFY_MULTISYMPLECTIC_LAWS_OK")
    return nothing
end

main()
