using ForwardDiff
using GeometricBase
using GeometricEquations
using GeometricSolutions: GeometricSolution
using LinearAlgebra: Diagonal, I, norm
using MultisymplecticIntegrators
using Symbolics
using Test

include("../helpers/allocations.jl")
include("../helpers/testsetup.jl")

# Minimal non-1-based 1D/2D wrapper to test 1-based indexing guards without adding dependencies.
struct ZeroBasedVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedVector) = (length(v.data),)
Base.axes(v::ZeroBasedVector) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedVector, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedVector, x, i::Int) = (v.data[i + 1] = x; v)

struct ZeroBasedMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(m::ZeroBasedMatrix) = size(m.data)
Base.axes(m::ZeroBasedMatrix) = (0:(size(m.data, 1) - 1), 0:(size(m.data, 2) - 1))
Base.getindex(m::ZeroBasedMatrix, i::Int, j::Int) = m.data[i + 1, j + 1]

# Custom D = 2 density whose derivatives return heterogeneous (Float32, Float64) momenta.
struct _HetMomentumDensity end
function (::_HetMomentumDensity)(u, v, w, p)
    return (v[1]^2 + v[2]^2 - w[1]^2 - w[2]^2) / 2
end
function MultisymplecticIntegrators.derivatives(::_HetMomentumDensity, u, v, w, p)
    return (
        u = (zero(Float32), zero(Float64)),
        v = (Float32(v[1]), Float64(v[2])),
        w = (-Float32(w[1]), -Float64(w[2]))
    )
end

# Generic D = 1 density without a `params` field, taking explicit parameters from the problem.
struct _ParamFreeWaveDensity end
(::_ParamFreeWaveDensity)(u, v, w, p) = (v^2 - p.c^2 * w^2) / 2
function MultisymplecticIntegrators.derivatives(::_ParamFreeWaveDensity, u, v, w, p)
    return (u = (zero(u[1]),), v = (v[1],), w = (-p.c^2 * w[1],))
end

@testset "Multisymplectic problem layer" begin
    @testset "MultisymplecticHamiltonian" begin
        @testset "Symbolic S and ∇S across models and precisions" begin
            # 1. Linear wave: S = (p^2 - π^2 / c^2) / 2
            u, p, πv, c = Symbolics.variable(:u), Symbolics.variable(:p),
            Symbolics.variable(:π), Symbolics.variable(:c)
            H_wave = MultisymplecticHamiltonian(
                (p^2 - πv^2 / c^2) / 2, [u, p, πv]; params = (c = 0.5,))
            @test is_linear_hamiltonian(H_wave)

            # 2. Sine-Gordon: S = (p^2 / c - π^2) / 2 + 1 - cos(u)
            H_sg = MultisymplecticHamiltonian(
                (p^2 / c - πv^2) / 2 + 1 - cos(u), [u, p, πv]; params = (c = 4.0,))
            @test !is_linear_hamiltonian(H_sg)

            # 3. Linear-in-z constant-gradient Hamiltonian: S = u
            H_const_grad = MultisymplecticHamiltonian(u, [u, p, πv])
            @test is_linear_hamiltonian(H_const_grad)

            # 4. Constant integer-literal Hamiltonian: S = 0
            H_zero = MultisymplecticHamiltonian(Symbolics.Num(0), [u, p, πv])
            @test is_linear_hamiltonian(H_zero)

            # 5. Coupled D = 2 vector wave (n = 6) with quartic β
            us = [Symbolics.variable(:u, i) for i in 1:2]
            ps = [Symbolics.variable(:p, i) for i in 1:2]
            πs = [Symbolics.variable(:π, i) for i in 1:2]
            βsym = Symbolics.variable(:β)
            msym = Symbolics.variable(:m)
            z6 = vcat(us, ps, πs)
            r2 = us[1]^2 + us[2]^2
            S_vec = (ps[1]^2 + ps[2]^2) / 2 - (πs[1]^2 + πs[2]^2) / (2 * c^2) +
                    msym^2 * r2 / 2 + βsym * r2^2 / 4
            H_vec = MultisymplecticHamiltonian(
                S_vec, z6; params = (c = 0.5, m = 0.4, β = 0.7))
            @test !is_linear_hamiltonian(H_vec)

            # 6. Spatially varying :x-dependent Hamiltonian
            xsym = Symbolics.variable(:x)
            S_x = (p^2 - (1 + (3 // 10) * sin(2 * xsym)) * πv^2 / c^2) / 2
            H_x = MultisymplecticHamiltonian(
                S_x, [u, p, πv]; params = (c = 0.7, x = 0.0))
            @test is_linear_hamiltonian(H_x)

            for T in (Float64, Float32, BigFloat)
                cval = T(0.7)
                z3 = T[T(0.35), T(-1.2), T(0.8)]
                g3 = zeros(T, 3)

                # Linear wave
                pw = (c = cval,)
                Sw_ref = (z3[2]^2 - z3[3]^2 / cval^2) / 2
                gw_ref = T[zero(T), z3[2], -z3[3] / cval ^ 2]
                Sw = H_wave(z3, pw)
                gw = gradient_S(H_wave, z3, pw)
                gradient_S!(g3, H_wave, z3, pw)
                assert_no_upcast(Sw, T)
                assert_no_upcast(gw, T)
                assert_no_upcast(g3, T)
                @test isapprox(Sw, Sw_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(gw, gw_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(g3, gw_ref; rtol = 8 * eps(T), atol = 8 * eps(T))

                # Sine-Gordon
                csg = T(3.5)
                psg = (c = csg,)
                Ssg_ref = (z3[2]^2 / csg - z3[3]^2) / 2 + one(T) - cos(z3[1])
                gsg_ref = T[sin(z3[1]), z3[2] / csg, -z3[3]]
                Ssg = H_sg(z3, psg)
                gsg = gradient_S(H_sg, z3, psg)
                gradient_S!(g3, H_sg, z3, psg)
                assert_no_upcast(Ssg, T)
                assert_no_upcast(gsg, T)
                assert_no_upcast(g3, T)
                @test isapprox(Ssg, Ssg_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(gsg, gsg_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(g3, gsg_ref; rtol = 8 * eps(T), atol = 8 * eps(T))

                # Constant-gradient S = u (integer literal outputs must promote to T)
                Scg = H_const_grad(z3)
                gcg = gradient_S(H_const_grad, z3)
                gradient_S!(g3, H_const_grad, z3)
                assert_no_upcast(Scg, T)
                assert_no_upcast(gcg, T)
                assert_no_upcast(g3, T)
                @test Scg == z3[1]
                @test gcg == T[one(T), zero(T), zero(T)]
                @test g3 == T[one(T), zero(T), zero(T)]

                # Constant integer-literal S = 0
                Sz = H_zero(z3)
                gz = gradient_S(H_zero, z3)
                gradient_S!(g3, H_zero, z3)
                assert_no_upcast(Sz, T)
                assert_no_upcast(gz, T)
                assert_no_upcast(g3, T)
                @test Sz == zero(T)
                @test gz == zeros(T, 3)
                @test g3 == zeros(T, 3)

                # Coupled D = 2 vector wave (n = 6)
                pvec = (c = T(0.6), m = T(0.4), β = T(0.7))
                z6v = T[T(0.3), T(-0.5), T(0.8), T(-0.2), T(0.4), T(-0.9)]
                g6 = zeros(T, 6)
                r2v = z6v[1]^2 + z6v[2]^2
                Svec_ref = (z6v[3]^2 + z6v[4]^2) / 2 -
                           (z6v[5]^2 + z6v[6]^2) / (2 * pvec.c^2) +
                           pvec.m^2 * r2v / 2 + pvec.β * r2v^2 / 4
                gvec_ref = T[
                    pvec.m ^ 2 * z6v[1] + pvec.β * r2v * z6v[1],
                    pvec.m ^ 2 * z6v[2] + pvec.β * r2v * z6v[2],
                    z6v[3],
                    z6v[4],
                    -z6v[5] / pvec.c ^ 2,
                    -z6v[6] / pvec.c ^ 2
                ]
                Svec = H_vec(z6v, pvec)
                gvec = gradient_S(H_vec, z6v, pvec)
                gradient_S!(g6, H_vec, z6v, pvec)
                assert_no_upcast(Svec, T)
                assert_no_upcast(gvec, T)
                assert_no_upcast(g6, T)
                @test isapprox(Svec, Svec_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(gvec, gvec_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(g6, gvec_ref; rtol = 8 * eps(T), atol = 8 * eps(T))

                # Reordered NamedTuple parameters resolve by name, not by position
                pvec_reord = (m = T(0.4), β = T(0.7), c = T(0.6))
                g6_reord = zeros(T, 6)
                Svec_reord = H_vec(z6v, pvec_reord)
                gvec_reord = gradient_S(H_vec, z6v, pvec_reord)
                gradient_S!(g6_reord, H_vec, z6v, pvec_reord)
                assert_no_upcast(Svec_reord, T)
                assert_no_upcast(gvec_reord, T)
                assert_no_upcast(g6_reord, T)
                @test isapprox(Svec_reord, Svec_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(gvec_reord, gvec_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(g6_reord, gvec_ref; rtol = 8 * eps(T), atol = 8 * eps(T))

                # Spatially varying :x-dependent Hamiltonian via point_parameters
                px0 = (c = T(0.7), x = zero(T))
                xpt = T(0.43)
                px = point_parameters(px0, xpt)
                a_x = one(T) + T(3) / T(10) * sin(2 * xpt)
                Sx_ref = (z3[2]^2 - a_x * z3[3]^2 / px.c^2) / 2
                gx_ref = T[zero(T), z3[2], -a_x * z3[3] / px.c ^ 2]
                Sx = H_x(z3, px)
                gx = gradient_S(H_x, z3, px)
                gradient_S!(g3, H_x, z3, px)
                assert_no_upcast(Sx, T)
                assert_no_upcast(gx, T)
                assert_no_upcast(g3, T)
                @test isapprox(Sx, Sx_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(gx, gx_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(g3, gx_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
            end

            # ForwardDiff.Dual support
            for T in (Float64, Float32)
                p_sg = (c = T(4.0),)
                z_base = T[T(0.4), T(-0.7), T(0.9)]
                fd_grad = ForwardDiff.gradient(z -> H_sg(z, p_sg), z_base)
                ana_grad = gradient_S(H_sg, z_base, p_sg)
                @test eltype(fd_grad) === T
                @test isapprox(fd_grad, ana_grad; rtol = 8 * eps(T), atol = 8 * eps(T))

                # ForwardDiff.jacobian through gradient_S!
                fd_hess = ForwardDiff.jacobian(
                    z -> begin
                        out = similar(z)
                        gradient_S!(out, H_sg, z, p_sg)
                        out
                    end, z_base)
                hess_ref = T[cos(z_base[1]) zero(T) zero(T);
                             zero(T) one(T)/p_sg.c zero(T);
                             zero(T) zero(T) -one(T)]
                @test isapprox(fd_hess, hess_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
            end

            # Hostile numeric inputs (scales, zero, subnormals, non-finite)
            for T in (Float64, Float32)
                pw = (c = T(0.7),)
                for s in (zero(T), -zero(T), nextfloat(zero(T)), floatmin(T), eps(T),
                    one(T), T(10)^(-4), T(10)^4)
                    zh = T[s, s, -s]
                    gh = zeros(T, 3)
                    gradient_S!(gh, H_wave, zh, pw)
                    @test all(isfinite, gh)
                    @test isfinite(H_wave(zh, pw))
                end
                for bad in (T(Inf), -T(Inf), T(NaN))
                    zh = T[bad, one(T), one(T)]
                    @test typeof(H_sg(zh, (c = T(4.0),))) === T
                end
            end

            # Zero-byte warm allocation behind a function barrier (skipped where --check-bounds=yes)
            if Base.JLOptions().check_bounds != 1
                @test min_allocated(collect, [1.0, 2.0, 3.0]) > 0
                for T in (Float64, Float32)
                    z3 = T[T(0.3), T(-0.8), T(0.5)]
                    g3 = zeros(T, 3)
                    @test min_allocated(gradient_S!, g3, H_wave, z3, (c = T(0.7),)) == 0
                    @test min_allocated(gradient_S!, g3, H_sg, z3, (c = T(4.0),)) == 0
                    @test min_allocated(gradient_S!, g3, H_const_grad, z3, NamedTuple()) ==
                          0
                    z6v = T[T(0.3), T(-0.5), T(0.8), T(-0.2), T(0.4), T(-0.9)]
                    g6 = zeros(T, 6)
                    @test min_allocated(
                        gradient_S!, g6, H_vec, z6v, (c = T(0.6), m = T(0.4), β = T(0.7))) ==
                          0
                    @test min_allocated(
                        gradient_S!, g3, H_x, z3, (c = T(0.7), x = T(0.43))) == 0
                end
            end

            # Valid Vector{Pair} params form at construction
            H_pair = MultisymplecticHamiltonian(
                (p^2 - πv^2 / c^2) / 2, [u, p, πv]; params = [:c => 0.7])
            @test H_pair.params == (c = 0.7,)
            @test isapprox(H_pair([0.0, 1.0, 0.7]), 0.0; atol = 8 * eps(Float64))

            # Strict guards
            @test_throws r"^ArgumentError:.*z_vars" MultisymplecticHamiltonian(
                Symbolics.Num(0), Symbolics.Num[])
            @test_throws r"^ArgumentError:.*not a symbolic variable" MultisymplecticHamiltonian(
                u^2 + p^2, [u + p])
            @test_throws r"^ArgumentError:.*duplicate" MultisymplecticHamiltonian(
                u^2, [u, u])
            @test_throws r"^ArgumentError:.*duplicate" MultisymplecticHamiltonian(
                u^2 + c, [u]; params = [:c => 1.0, :c => 2.0])
            @test_throws r"^ArgumentError:.*collides" MultisymplecticHamiltonian(
                u^2, [u]; params = (u = 1.0,))
            @test_throws r"^ArgumentError:.*Bool" MultisymplecticHamiltonian(
                u^2 + c, [u]; params = (c = true,))
            @test_throws r"^ArgumentError:.*real" MultisymplecticHamiltonian(
                u^2 + c, [u]; params = (c = 1.0 + 2.0im,))
            @test_throws r"^ArgumentError:.*real" MultisymplecticHamiltonian(
                u^2 + c, [u]; params = (c = "bad",))
            @test_throws r"^ArgumentError:.*NamedTuple" H_const_grad([0.1, 0.2, 0.3], 123)
            @test_throws r"^ArgumentError:.*NamedTuple" gradient_S(
                H_const_grad, [0.1, 0.2, 0.3], "bad")
            @test_throws r"^ArgumentError:.*NamedTuple" gradient_S!(
                zeros(3), H_const_grad, [0.1, 0.2, 0.3], 123)

            z3 = [0.3, -1.2, 0.8]
            g3 = zeros(3)
            # Wrong lengths -> DimensionMismatch
            @test_throws r"^DimensionMismatch:.*z has length" H_wave([0.3, -1.2], (c = 0.5,))
            @test_throws r"^DimensionMismatch:.*z has length" gradient_S(
                H_wave, [0.3, -1.2], (c = 0.5,))
            @test_throws r"^DimensionMismatch:.*z has length" gradient_S!(
                g3, H_wave, [0.3, -1.2], (c = 0.5,))
            @test_throws r"^DimensionMismatch:.*g has length" gradient_S!(
                zeros(2), H_wave, z3, (c = 0.5,))
            @test_throws r"^DimensionMismatch:.*g has length" gradient_S!(
                zeros(4), H_wave, z3, (c = 0.5,))

            # Non-1-based indexing -> ArgumentError
            @test_throws r"^ArgumentError:.*offset arrays" H_wave(
                ZeroBasedVector(copy(z3)), (c = 0.5,))
            @test_throws r"^ArgumentError:.*offset arrays" gradient_S(
                H_wave, ZeroBasedVector(copy(z3)), (c = 0.5,))
            @test_throws r"^ArgumentError:.*offset arrays" gradient_S!(
                ZeroBasedVector(zeros(3)), H_wave, z3, (c = 0.5,))
            @test_throws r"^ArgumentError:.*offset arrays" gradient_S!(
                g3, H_wave, ZeroBasedVector(copy(z3)), (c = 0.5,))

            # Aliasing guard -> ArgumentError naming alias, leaving buffer untouched
            sentinel = [1.25, -2.5, 3.75]
            @test_throws r"^ArgumentError:.*alias" gradient_S!(
                sentinel, H_wave, sentinel, (c = 0.5,))
            @test sentinel == [1.25, -2.5, 3.75]
            buf = [1.0, 2.0, 3.0, 4.0]
            @test_throws r"^ArgumentError:.*alias" gradient_S!(
                view(buf, 1:3), H_wave, view(buf, 2:4), (c = 0.5,))
            @test buf == [1.0, 2.0, 3.0, 4.0]

            # Narrowing guard -> ArgumentError leaving nonzero sentinel untouched
            g_narrow = Float32[7.5f0, -3.25f0, 1.5f0]
            @test_throws r"^ArgumentError:.*narrow" gradient_S!(
                g_narrow, H_wave, [0.3, -1.2, 0.8], (c = 0.5,))
            @test g_narrow == Float32[7.5f0, -3.25f0, 1.5f0]
            @test_throws r"^ArgumentError:.*narrow" gradient_S!(
                g_narrow, H_wave, Float32[0.3, -1.2, 0.8], (c = 0.5,))
            @test g_narrow == Float32[7.5f0, -3.25f0, 1.5f0]
            H_f64_lit = MultisymplecticHamiltonian(0.1 * u + 0.5 * p^2, [u, p, πv])
            @test_throws r"^ArgumentError:.*narrow" gradient_S!(
                g_narrow, H_f64_lit, Float32[0.3, -1.2, 0.8])
            @test g_narrow == Float32[7.5f0, -3.25f0, 1.5f0]
            g_int = [11, 22, 33]
            @test_throws r"^ArgumentError:.*narrow" gradient_S!(
                g_int, H_wave, [0.3, -1.2, 0.8], (c = 0.5,))
            @test g_int == [11, 22, 33]
            # Widening g is lossless and allowed
            g_wide = zeros(Float64, 3)
            gradient_S!(g_wide, H_wave, Float32[0.3, -1.2, 0.8], (c = 0.5f0,))
            @test isapprox(g_wide, [0.0, -1.2, -3.2]; rtol = 8 * eps(Float32))

            # Bool / Complex / non-real refusals
            @test_throws r"^ArgumentError:.*Bool" H_wave([true, false, true], (c = 0.5,))
            @test_throws r"^ArgumentError:.*real" H_wave(
                ComplexF64[1, 2, 3], (c = 0.5,))
            @test_throws r"^ArgumentError:.*Bool" H_wave(z3, (c = true,))
            @test_throws r"^ArgumentError:.*real" H_wave(z3, (c = 1.0 + 2.0im,))
            @test_throws r"^ArgumentError:.*Bool" gradient_S(
                H_wave, [true, false, true], (c = 0.5,))
            @test_throws r"^ArgumentError:.*real" gradient_S(
                H_wave, ComplexF64[1, 2, 3], (c = 0.5,))
            @test_throws r"^ArgumentError:.*Bool" gradient_S(
                H_wave, z3, (c = true,))
            @test_throws r"^ArgumentError:.*real" gradient_S(
                H_wave, z3, (c = 1.0 + 2.0im,))
            @test_throws r"^ArgumentError:.*Bool" gradient_S!(
                [true, false, true], H_wave, z3, (c = 0.5,))
            @test_throws r"^ArgumentError:.*real" gradient_S!(
                ComplexF64[0, 0, 0], H_wave, z3, (c = 0.5,))
            @test_throws r"^ArgumentError:.*Bool" gradient_S!(
                g3, H_wave, [true, false, true], (c = 0.5,))
            @test_throws r"^ArgumentError:.*real" gradient_S!(
                g3, H_wave, ComplexF64[1, 2, 3], (c = 0.5,))
            @test_throws r"^ArgumentError:.*Bool" gradient_S!(
                g3, H_wave, z3, (c = true,))
            @test_throws r"^ArgumentError:.*real" gradient_S!(
                g3, H_wave, z3, (c = 1.0 + 2.0im,))
        end
    end

    @testset "MultisymplecticPDEProblem and image_basis" begin
        u, p, πv, c = Symbolics.variable(:u), Symbolics.variable(:p),
        Symbolics.variable(:π), Symbolics.variable(:c)
        H_wave = MultisymplecticHamiltonian(
            (p^2 - πv^2 / c^2) / 2, [u, p, πv]; params = (c = 0.5,))

        K_base(T) = T[0 -1 0; 1 0 0; 0 0 0]
        L_base(T) = T[0 0 -1; 0 0 0; 1 0 0]

        @testset "Valid periodic and Dirichlet problems and GeometricSolution" for T in (
            Float64, Float32, BigFloat)
            K = K_base(T)
            L = L_base(T)
            params = (c = T(0.5),)
            ics_fn = (x, pr) -> hcat(sin.(2 * T(π) .* x), zeros(T, length(x)),
                -pr.c^2 * 2 * T(π) .* cos.(2 * T(π) .* x))
            bcs_fn = (t, pr) -> (left = T[zero(T), zero(T), -pr.c ^ 2 * 2 * T(π)],
                right = T[zero(T), zero(T), -pr.c ^ 2 * 2 * T(π)])
            force_fn = (t, x, pr) -> T[zero(T), zero(T), zero(T)]

            # Periodic
            prob_p = MultisymplecticPDEProblem(K, L, H_wave;
                D = 1,
                bc = :periodic,
                ics_function = ics_fn,
                timespan = (zero(T), T(1)),
                timestep = T(0.25),
                xspan = (zero(T), one(T)),
                xstep = T(0.125),
                params = params,
                forcing = force_fn)
            @test prob_p isa MultisymplecticPDEProblem{T}
            @test datatype(prob_p) === T
            @test timetype(prob_p) === T
            @test arrtype(prob_p) === Vector{T}
            @test equtype(prob_p) === MultisymplecticEquation{typeof(params)}
            @test equation(prob_p) === MultisymplecticEquation{typeof(params)}()
            @test state_dim(prob_p) == 3
            @test components(prob_p) == 1
            @test spatial_bc(prob_p) === :periodic
            @test is_periodic(prob_p)
            @test hamiltonian(prob_p) === H_wave
            sm = structure_matrices(prob_p)
            @test eltype(sm.K) === T && eltype(sm.L) === T
            @test sm.K == K && sm.L == L
            @test periodicity(prob_p) == (z = NullPeriodicity(),)
            @test periodicity(equation(prob_p)) == NullPeriodicity()
            @test ntime(prob_p) == 4
            @test xspan(prob_p) == (zero(T), one(T))
            @test xstep(prob_p) == T(0.125)
            @test timespan(prob_p) == (zero(T), T(1))
            @test timestep(prob_p) == T(0.25)
            @test parameters(prob_p) == params

            # Periodic xgrid must have nc distinct nodes, no duplicate right endpoint, and a concrete type
            xg_p = @inferred xgrid(prob_p)
            @test length(xg_p) == 8
            @test first(xg_p) == zero(T)
            @test last(xg_p) < one(T)
            @test isapprox(step(xg_p) * length(xg_p), one(T); rtol = 8 * eps(T))
            @test all(>(zero(T)), diff(xg_p))

            # GeometricSolution construction
            sol_p = GeometricSolution(prob_p)
            @test datatype(sol_p) === T
            @test ntime(sol_p) == ntime(prob_p)
            @test compute_vectorfields!(initialstate(prob_p), prob_p) === nothing
            @test occursin("MultisymplecticPDEProblem", sprint(show, prob_p))

            # Caller mutation isolation
            K_copy = copy(K)
            L_copy = copy(L)
            K[1, 2] = T(99)
            L[1, 3] = T(-99)
            @test prob_p.K == K_copy
            @test prob_p.L == L_copy
            st0 = initialstate(prob_p)
            @test any(!iszero, prob_p.ics)
            @test st0.z == vec(prob_p.ics)
            st0.z[1] = T(123)
            @test prob_p.ics[1, 1] != T(123)

            # Dirichlet
            prob_d = MultisymplecticPDEProblem(K_copy, L_copy, H_wave;
                D = 1,
                bc = :dirichlet,
                ics_function = ics_fn,
                bcs_function = bcs_fn,
                timespan = (zero(T), T(1)),
                timestep = T(0.25),
                xspan = (zero(T), one(T)),
                xstep = T(0.125),
                params = params)
            @test spatial_bc(prob_d) === :dirichlet
            @test !is_periodic(prob_d)
            xg_d = @inferred xgrid(prob_d)
            @test typeof(xg_d) === typeof(xg_p)
            @test length(xg_d) == 9
            @test first(xg_d) == zero(T)
            @test last(xg_d) == one(T)
            sol_d = GeometricSolution(prob_d)
            @test datatype(sol_d) === T
        end

        @testset "Invalid edges rejected" begin
            K = K_base(Float64)
            L = L_base(Float64)
            default_p = (c = 0.5,)
            ics_fn = (x, pr) -> zeros(Float64, length(x), 3)
            mk(; K = K, L = L, H = H_wave, D = 1, bc = :periodic, ics = ics_fn,
                bcs = nothing, tspan = (0.0, 1.0), dt = 0.25, xspan = (0.0, 1.0),
                dx = 0.125, params = default_p, forcing = nothing) = MultisymplecticPDEProblem(
                K, L, H; D = D, bc = bc, ics_function = ics, bcs_function = bcs,
                timespan = tspan, timestep = dt, xspan = xspan, xstep = dx,
                params = params, forcing = forcing)

            # Non-skew K or L
            @test_throws r"^ArgumentError:.*skew-symmetric" mk(K = [0.0 1.0 0.0;
                                                                    1.0 0.0 0.0;
                                                                    0.0 0.0 0.0])
            @test_throws r"^ArgumentError:.*skew-symmetric" mk(K = [1e-6 -1.0 0.0;
                                                                    1.0 0.0 0.0;
                                                                    0.0 0.0 0.0])
            @test_throws r"^ArgumentError:.*skew-symmetric" mk(L = [0.0 0.0 1.0;
                                                                    0.0 0.0 0.0;
                                                                    1.0 0.0 0.0])
            @test_throws r"^ArgumentError:.*skew-symmetric" mk(
                K = [0.0 1e-10 0.0; 1e-10 0.0 0.0; 0.0 0.0 0.0])

            # Mismatched / non-square / empty K, L
            @test_throws r"^DimensionMismatch:.*same size" mk(K = zeros(2, 2))
            @test_throws r"^DimensionMismatch:.*square" mk(
                K = zeros(2, 3), L = zeros(2, 3))
            @test_throws r"^DimensionMismatch:.*hamiltonian dimension" mk(
                K = zeros(2, 2), L = zeros(2, 2))
            @test_throws r"^ArgumentError:.*non-empty" mk(
                K = zeros(0, 0), L = zeros(0, 0))

            # Non-finite / Bool / Complex / abstract invalid entries in K, L
            K_nan = copy(K)
            K_nan[1, 2] = NaN
            K_nan[2, 1] = NaN
            @test_throws r"^ArgumentError:.*finite" mk(K = K_nan)
            L_inf = copy(L)
            L_inf[1, 3] = Inf
            L_inf[3, 1] = -Inf
            @test_throws r"^ArgumentError:.*finite" mk(L = L_inf)
            @test_throws r"^ArgumentError:.*Bool" mk(K = falses(3, 3))
            @test_throws r"^ArgumentError:.*real" mk(K = zeros(ComplexF64, 3, 3))
            K_abs = Any[0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 "x"]
            @test_throws r"^ArgumentError:.*real" mk(K = K_abs)

            # Element type & span / step guards
            @test_throws r"^ArgumentError:.*Float16" mk(
                tspan = (Float16(0), Float16(1)), dt = Float16(0.25),
                xspan = (Float16(0), Float16(1)), dx = Float16(0.25))
            @test_throws r"^ArgumentError:.*float" mk(tspan = Real[0.0, 1.0])
            @test_throws r"^ArgumentError:.*concrete" mk(tspan = AbstractFloat[0.0, 1.0])
            @test_throws r"^ArgumentError:.*finite" mk(tspan = (0.0, Inf))
            @test_throws r"^ArgumentError:.*finite" mk(tspan = (NaN, 1.0))
            @test_throws r"^ArgumentError:.*increase" mk(tspan = (1.0, 0.0))
            @test_throws r"^ArgumentError:.*increase" mk(xspan = (1.0, 1.0))
            @test_throws r"^ArgumentError:.*Bool" mk(dt = true)
            @test_throws r"^ArgumentError:.*Bool" mk(dx = true)
            @test_throws r"^ArgumentError:.*positive" mk(dt = 0.0)
            @test_throws r"^ArgumentError:.*positive" mk(dx = -0.1)
            @test_throws r"^ArgumentError:.*Int" mk(dt = nextfloat(0.0))
            @test_throws r"^ArgumentError:.*Int" mk(dx = nextfloat(0.0))
            @test_throws r"^ArgumentError:.*zero width" mk(
                xspan = (1.0, nextfloat(1.0, 2)), dx = eps(1.0) / 2)
            @test_throws r"^ArgumentError:.*too large" mk(dx = 2.0)

            # D guards
            @test_throws r"^ArgumentError:.*D" mk(D = 0)
            @test_throws r"^ArgumentError:.*Bool" mk(D = true)
            @test_throws r"^ArgumentError:.*D" mk(D = BigInt(10)^30)

            # BC guards
            @test_throws r"^ArgumentError:.*bc" mk(bc = :neumann)
            @test_throws r"^ArgumentError:.*bcs_function" mk(
                bc = :dirichlet, bcs = nothing)
            @test_throws r"^DimensionMismatch:.*bcs_function\(\)\.left" mk(
                bc = :dirichlet, bcs = (t, p) -> (left = zeros(2), right = zeros(3)))
            @test_throws r"^ArgumentError:.*finite" mk(
                bc = :dirichlet, bcs = (t, p) -> (left = [NaN, 0.0, 0.0], right = zeros(3)))
            @test_throws r"^ArgumentError:.*Bool" mk(
                bc = :dirichlet, bcs = (t, p) -> (
                    left = [true, false, true], right = zeros(3)))
            @test_throws r"^ArgumentError:.*real" mk(
                bc = :dirichlet, bcs = (t, p) -> (
                    left = ComplexF64[1, 2, 3], right = zeros(3)))
            @test_throws r"^ArgumentError:.*offset arrays" mk(
                bc = :dirichlet,
                bcs = (t, p) -> (left = ZeroBasedVector([1.0, 2.0, 3.0]), right = zeros(3)))
            @test_throws r"^ArgumentError:.*finite" mk(
                K = Float32.(K), L = Float32.(L),
                ics = (x, p) -> zeros(Float32, length(x), 3),
                tspan = (0.0f0, 1.0f0), dt = 0.25f0, xspan = (0.0f0, 1.0f0), dx = 0.125f0,
                params = (c = 0.5f0,), bc = :dirichlet,
                bcs = (t, p) -> (left = [1e40, 0.0, 0.0], right = Float32[0, 0, 0]))
            @test_throws r"^ArgumentError:.*left" mk(
                bc = :dirichlet, bcs = (t, p) -> (a = zeros(3), b = zeros(3)))

            # ics / forcing guards
            @test_throws r"^DimensionMismatch:.*ics_function returned size" mk(
                ics = (x, p) -> zeros(length(x), 2))
            @test_throws r"^ArgumentError:.*finite" mk(
                ics = (x, p) -> fill(NaN, length(x), 3))
            @test_throws r"^DimensionMismatch:.*forcing has length" mk(
                forcing = (t, x, p) -> [1.0, 2.0])
            @test_throws r"^ArgumentError:.*collection" mk(forcing = (t, x, p) -> 1.0)
            @test_throws r"^ArgumentError:.*finite" mk(
                forcing = (t, x, p) -> [1.0, NaN, 0.0])
            @test_throws r"^ArgumentError:.*Bool" mk(
                forcing = (t, x, p) -> [true, false, true])
            @test_throws r"^ArgumentError:.*offset arrays" mk(
                forcing = (t, x, p) -> ZeroBasedVector([1.0, 2.0, 3.0]))
            @test_throws r"^ArgumentError:.*finite" mk(
                K = Float32.(K), L = Float32.(L),
                ics = (x, p) -> zeros(Float32, length(x), 3),
                tspan = (0.0f0, 1.0f0), dt = 0.25f0, xspan = (0.0f0, 1.0f0), dx = 0.125f0,
                params = (c = 0.5f0,), forcing = (t, x, p) -> [1e40, 0.0, 0.0])

            # ForwardDiff.Dual inputs rejected with ArgumentError (never MethodError)
            d1 = ForwardDiff.Dual(1.0, 1.0)
            @test_throws r"^ArgumentError:.*real" mk(xspan = (0.0, d1))
            @test_throws r"^ArgumentError:.*real" mk(dt = ForwardDiff.Dual(0.25, 1.0))
            @test_throws r"^ArgumentError:.*real" mk(dx = ForwardDiff.Dual(0.125, 1.0))
            K_dual = ForwardDiff.Dual.(K, 1.0)
            @test_throws r"^ArgumentError:.*real" mk(K = K_dual)
            @test_throws r"^ArgumentError:.*real" mk(L = ForwardDiff.Dual.(L, 1.0))
            @test_throws r"^ArgumentError:.*real" mk(
                ics = (x, p) -> fill(d1, length(x), 3))
            @test_throws r"^ArgumentError:.*real" mk(
                bc = :dirichlet, bcs = (t, p) -> (left = [d1, 0.0, 0.0], right = zeros(3)))
            @test_throws r"^ArgumentError:.*real" mk(
                forcing = (t, x, p) -> [d1, 0.0, 0.0])

            # Positional inner constructor enforces geometry, matrix, stored-ics, bcs, and forcing invariants
            @test_throws r"^ArgumentError:.*skew-symmetric" MultisymplecticPDEProblem(
                [0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0], L, H_wave, default_p, 1,
                :periodic, ics_fn, nothing, nothing, zeros(8, 3), (0.0, 1.0), 0.25,
                (0.0, 1.0), 0.125, nothing)
            @test_throws r"^ArgumentError:.*D" MultisymplecticPDEProblem(
                K, L, H_wave, default_p, 0, :periodic, ics_fn, nothing, nothing,
                zeros(8, 3), (0.0, 1.0), 0.25, (0.0, 1.0), 0.125, nothing)
            @test_throws r"^ArgumentError:.*bc" MultisymplecticPDEProblem(
                K, L, H_wave, default_p, 1, :bogus, ics_fn, nothing, nothing,
                zeros(8, 3), (0.0, 1.0), 0.25, (0.0, 1.0), 0.125, nothing)
            @test_throws r"^ArgumentError:.*increase" MultisymplecticPDEProblem(
                K, L, H_wave, default_p, 1, :periodic, ics_fn, nothing, nothing,
                zeros(8, 3), (2.0, 1.0), 0.25, (0.0, 1.0), 0.125, nothing)
            @test_throws r"^ArgumentError:.*positive" MultisymplecticPDEProblem(
                K, L, H_wave, default_p, 1, :periodic, ics_fn, nothing, nothing,
                zeros(8, 3), (0.0, 1.0), -0.1, (0.0, 1.0), 0.125, nothing)
            @test_throws r"^DimensionMismatch:.*bcs_function\(\)\.left" MultisymplecticPDEProblem(
                K, L, H_wave, default_p, 1, :dirichlet, ics_fn,
                (t, p) -> (left = zeros(2), right = zeros(3)), nothing,
                zeros(9, 3), (0.0, 1.0), 0.25, (0.0, 1.0), 0.125, nothing)
            @test_throws r"^ArgumentError:.*finite" MultisymplecticPDEProblem(
                K, L, H_wave, default_p, 1, :dirichlet, ics_fn,
                (t, p) -> (left = [NaN, 0.0, 0.0], right = zeros(3)), nothing,
                zeros(9, 3), (0.0, 1.0), 0.25, (0.0, 1.0), 0.125, nothing)
            @test_throws r"^DimensionMismatch:.*forcing has length" MultisymplecticPDEProblem(
                K, L, H_wave, default_p, 1, :periodic, ics_fn, nothing, nothing,
                zeros(8, 3), (0.0, 1.0), 0.25, (0.0, 1.0), 0.125,
                (t, x, p) -> [1.0, 2.0])
            @test_throws r"^ArgumentError:.*real" MultisymplecticPDEProblem(
                K, L, H_wave, default_p, 1, :periodic, ics_fn, nothing, nothing,
                zeros(8, 3), (0.0, 1.0), 0.25, (0.0, 1.0), 0.125,
                (t, x, p) -> [d1, 0.0, 0.0])
        end

        @testset "image_basis across precisions, ranks, scales, and spectra" begin
            for T in (Float64, Float32, BigFloat)
                K = K_base(T)
                K_orig = copy(K)
                Q = image_basis(K)
                @test Q isa Matrix{T}
                @test size(Q) == (3, 2)
                @test K == K_orig
                @test isapprox(Q' * Q, Matrix{T}(I, 2, 2);
                    rtol = 16 * eps(T), atol = 16 * eps(T))
                @test isapprox(Q * (Q' * K), K;
                    rtol = 16 * eps(T), atol = 16 * eps(T))

                # Zero and empty matrices
                Z0 = zeros(T, 4, 4)
                Q0 = image_basis(Z0)
                @test Q0 isa Matrix{T} && size(Q0) == (4, 0)
                E0 = zeros(T, 0, 0)
                QE = image_basis(E0)
                @test QE isa Matrix{T} && size(QE) == (0, 0)

                # Extreme scales
                scales = T === Float64 ? (3e8, 3e-8, 1e160, 1e-160) :
                         T === Float32 ? (3.0f8, 3.0f-8, 1.0f30, 1.0f-30) :
                         (BigFloat(10)^200, BigFloat(10)^(-200))
                for s in scales
                    Ms = s .* K
                    Qs = image_basis(Ms)
                    @test Qs isa Matrix{T} && size(Qs) == (3, 2)
                    @test isapprox(Qs' * Qs, Matrix{T}(I, 2, 2);
                        rtol = 16 * eps(T), atol = 16 * eps(T))
                    @test isapprox(Qs * (Qs' * K), K;
                        rtol = 16 * eps(T), atol = 16 * eps(T))
                end
                if T === Float64 || T === Float32
                    # Matrix whose Frobenius norm exceeds floatmax(T); fails without power-of-two rescaling
                    a_big = T(0.8) * floatmax(T)
                    K4_unit = T[0 -1 1 0; 1 0 0 -1; -1 0 0 1; 0 1 -1 0]
                    M_big = a_big .* K4_unit
                    Q_big = image_basis(M_big)
                    @test Q_big isa Matrix{T} && size(Q_big) == (4, 2)
                    @test all(isfinite, Q_big)
                    @test isapprox(Q_big' * Q_big, Matrix{T}(I, 2, 2);
                        rtol = 16 * eps(T), atol = 16 * eps(T))
                    @test isapprox(Q_big * (Q_big' * K4_unit), K4_unit;
                        rtol = 16 * eps(T), atol = 16 * eps(T))

                    # Extreme column dynamic range: rtol = 0 preserves nonzero columns; default rtol truncates
                    a_dr = T === Float64 ? ldexp(one(T), 600) : ldexp(one(T), 100)
                    b_dr = T === Float64 ? ldexp(one(T), -600) : ldexp(one(T), -100)
                    Q_dr0 = image_basis(Diagonal(T[a_dr, b_dr]); rtol = zero(T))
                    @test Q_dr0 isa Matrix{T} && size(Q_dr0) == (2, 2)
                    @test isapprox(Q_dr0' * Q_dr0, Matrix{T}(I, 2, 2);
                        rtol = 16 * eps(T), atol = 16 * eps(T))
                    Q_dr_sub = image_basis(
                        Diagonal(T[floatmax(T), nextfloat(zero(T))]); rtol = zero(T))
                    @test Q_dr_sub isa Matrix{T} && size(Q_dr_sub) == (2, 2)
                    Q_dr_perm = image_basis(
                        T[zero(T) b_dr; a_dr zero(T)]; rtol = zero(T))
                    @test Q_dr_perm isa Matrix{T} && size(Q_dr_perm) == (2, 2)
                    Q_dr_zcol = image_basis(
                        T[a_dr zero(T); a_dr zero(T)]; rtol = zero(T))
                    @test Q_dr_zcol isa Matrix{T} && size(Q_dr_zcol) == (2, 1)
                    Q_dr_def = image_basis(Diagonal(T[a_dr, b_dr]))
                    @test Q_dr_def isa Matrix{T} && size(Q_dr_def) == (2, 1)
                end

                # Graded spectrum
                sigmas = T === Float64 ? T[1, 1e-4, 1e-8, 0] :
                         T === Float32 ? T[1, 1e-2, 1e-4, 0] :
                         T[1, BigFloat(10) ^ (-15), BigFloat(10) ^ (-30), 0]
                # Orthogonal householder-like mix
                θ = T(0.7)
                U4 = T[cos(θ) -sin(θ) 0 0;
                       sin(θ) cos(θ) 0 0;
                       0 0 cos(2θ) -sin(2θ);
                       0 0 sin(2θ) cos(2θ)]
                Mg = U4 * Diagonal(sigmas) * U4'
                Qg = image_basis(Mg)
                @test Qg isa Matrix{T} && size(Qg) == (4, 3)
                @test isapprox(Qg' * Qg, Matrix{T}(I, 3, 3);
                    rtol = 64 * eps(T), atol = 64 * eps(T))
                @test isapprox(Qg * (Qg' * Mg), Mg;
                    rtol = 64 * eps(T), atol = 64 * eps(T))
            end

            # Invalid image_basis inputs
            @test_throws r"^ArgumentError:.*finite" image_basis([0.0 NaN; 0.0 0.0])
            @test_throws r"^ArgumentError:.*finite" image_basis([0.0 Inf; -Inf 0.0])
            @test_throws r"^ArgumentError:.*Bool" image_basis(falses(2, 2))
            @test_throws r"^ArgumentError:.*real" image_basis(zeros(ComplexF64, 2, 2))
            @test_throws r"^ArgumentError:.*offset arrays" image_basis(
                ZeroBasedMatrix(zeros(2, 2)))
            @test_throws r"^ArgumentError:.*rtol" image_basis(zeros(2, 2); rtol = -1.0)
            @test_throws r"^ArgumentError:.*rtol" image_basis(
                [1.0 0.0; 0.0 1.0]; rtol = ForwardDiff.Dual(1e-8, 1.0))
            @test_throws r"^ArgumentError:.*real" image_basis(
                ForwardDiff.Dual.([1.0 0.0; 0.0 1.0], 1.0))
        end
    end

    @testset "Covariant Legendre transform and multisymplectic_problem" begin
        @testset "Converted S and ∇S match independent hand-written formulas" for T in (
            Float64, Float32, BigFloat)
            # 1. Wave D = 1 and D = 2 with m and β
            c_w, m_w, β_w = T(0.5), T(0.5), T(0.3)
            dw = Wave.density(; params = (c = c_w,), m = m_w, β = β_w)
            for D in (1, 2)
                lt = covariant_legendre_transform(dw, D)
                @test size(lt.K) == (3D, 3D) && size(lt.L) == (3D, 3D)
                @test eltype(lt.K) === T && eltype(lt.L) === T
                # Canonical K and L blocks
                K_exp = zeros(T, 3D, 3D)
                L_exp = zeros(T, 3D, 3D)
                for d in 1:D
                    K_exp[d, D + d] = -one(T)
                    K_exp[D + d, d] = one(T)
                    L_exp[d, 2D + d] = -one(T)
                    L_exp[2D + d, d] = one(T)
                end
                @test lt.K == K_exp
                @test lt.L == L_exp

                z = T[T(0.2 + 0.15 * i) * (isodd(i) ? one(T) : -one(T)) for i in 1:(3D)]
                S_ref = zero(T)
                g_ref = zeros(T, 3D)
                for d in 1:D
                    ud, pd, πd = z[d], z[D + d], z[2D + d]
                    S_ref += pd^2 / 2 - πd^2 / (2 * c_w^2) + m_w^2 * ud^2 / 2 +
                             β_w * ud^4 / 4
                    g_ref[d] = m_w^2 * ud + β_w * ud^3
                    g_ref[D + d] = pd
                    g_ref[2D + d] = -πd / c_w^2
                end
                S_got = lt.hamiltonian(z, (c = c_w,))
                g_got = gradient_S(lt.hamiltonian, z, (c = c_w,))
                assert_no_upcast(S_got, T)
                assert_no_upcast(g_got, T)
                @test isapprox(S_got, S_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(g_got, g_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
            end

            # 2. SineGordon
            c_sg = T(4.0)
            dsg = SineGordon.density(; params = (c = c_sg,))
            lt_sg = covariant_legendre_transform(dsg)
            z_sg = T[T(0.6), T(-0.9), T(1.1)]
            S_sg_ref = z_sg[2]^2 / (2 * c_sg) - z_sg[3]^2 / 2 + one(T) - cos(z_sg[1])
            g_sg_ref = T[sin(z_sg[1]), z_sg[2] / c_sg, -z_sg[3]]
            S_sg_got = lt_sg.hamiltonian(z_sg, (c = c_sg,))
            g_sg_got = gradient_S(lt_sg.hamiltonian, z_sg, (c = c_sg,))
            assert_no_upcast(S_sg_got, T)
            assert_no_upcast(g_sg_got, T)
            @test isapprox(S_sg_got, S_sg_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
            @test isapprox(g_sg_got, g_sg_ref; rtol = 8 * eps(T), atol = 8 * eps(T))

            # 3. VectorWave.VectorDensity D = 2 coupled
            c_v, m_v, β_v = T(0.5), T(0.4), T(0.7)
            dv = VectorWave.vector_density(;
                params = (c = c_v,), D = 2, m = m_v, β = β_v)
            lt_v = covariant_legendre_transform(dv)
            @test size(lt_v.K) == (6, 6) && eltype(lt_v.K) === T
            zv = T[T(0.3), T(-0.5), T(0.7), T(-0.4), T(0.2), T(-0.8)]
            r2 = zv[1]^2 + zv[2]^2
            Sv_ref = (zv[3]^2 + zv[4]^2) / 2 - (zv[5]^2 + zv[6]^2) / (2 * c_v^2) +
                     m_v^2 * r2 / 2 + β_v * r2^2 / 4
            gv_ref = T[m_v ^ 2 * zv[1] + β_v * r2 * zv[1],
                m_v ^ 2 * zv[2] + β_v * r2 * zv[2],
                zv[3], zv[4], -zv[5] / c_v ^ 2, -zv[6] / c_v ^ 2]
            Sv_got = lt_v.hamiltonian(zv, (c = c_v,))
            gv_got = gradient_S(lt_v.hamiltonian, zv, (c = c_v,))
            assert_no_upcast(Sv_got, T)
            assert_no_upcast(gv_got, T)
            @test isapprox(Sv_got, Sv_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
            @test isapprox(gv_got, gv_ref; rtol = 8 * eps(T), atol = 8 * eps(T))

            # 4. Non-diagonal coupled (v, w) density: L = v^2/2 + (1/4) v w - c^2 w^2 / 2
            u, v, w, cs = Symbolics.variable(:u), Symbolics.variable(:v),
            Symbolics.variable(:w), Symbolics.variable(:c)
            d_cross = LagrangianDensity(
                v^2 / 2 + (1 // 4) * v * w - cs^2 * w^2 / 2, u, v, w;
                params = (c = c_w,))
            lt_cross = covariant_legendre_transform(d_cross)
            # Verify Legendre identity on a concrete (u, v, w) point
            u0, v0, w0 = T(0.3), T(0.7), T(-0.5)
            p0 = v0 + w0 / 4
            π0 = v0 / 4 - c_w^2 * w0
            zc = T[u0, p0, π0]
            Lc = v0^2 / 2 + v0 * w0 / 4 - c_w^2 * w0^2 / 2
            @test isapprox(lt_cross.hamiltonian(zc, (c = c_w,)), p0 * v0 + π0 * w0 - Lc;
                rtol = 16 * eps(T), atol = 16 * eps(T))
            @test isapprox(gradient_S(lt_cross.hamiltonian, zc, (c = c_w,)),
                T[zero(T), v0, w0]; rtol = 16 * eps(T), atol = 16 * eps(T))

            # 4b. Symbolic pivoting avoids artificial u = 0 division for H_vw = [u 1; 1 0] and [u c; c 0]
            d_piv = LagrangianDensity(u * v^2 / 2 + v * w, u, v, w)
            lt_piv = covariant_legendre_transform(d_piv; T = T)
            z_piv = T[zero(T), T(2), T(3)]
            S_piv = lt_piv.hamiltonian(z_piv)
            g_piv = gradient_S(lt_piv.hamiltonian, z_piv)
            assert_no_upcast(S_piv, T)
            assert_no_upcast(g_piv, T)
            @test isapprox(S_piv, T(6); rtol = 8 * eps(T), atol = 8 * eps(T))
            @test isapprox(g_piv, T[T(-4.5), T(3), T(2)]; rtol = 8 * eps(T), atol = 8 *
                                                                                    eps(T))
            d_piv_c = LagrangianDensity(
                u * v^2 / 2 + cs * v * w, u, v, w; params = (c = T(2),))
            lt_piv_c = covariant_legendre_transform(d_piv_c; T = T)
            S_piv_c = lt_piv_c.hamiltonian(z_piv, (c = T(2),))
            g_piv_c = gradient_S(lt_piv_c.hamiltonian, z_piv, (c = T(2),))
            assert_no_upcast(S_piv_c, T)
            assert_no_upcast(g_piv_c, T)
            @test isapprox(S_piv_c, T(3); rtol = 8 * eps(T), atol = 8 * eps(T))
            @test isapprox(g_piv_c, T[T(-1.125), T(1.5), T(1)];
                rtol = 8 * eps(T), atol = 8 * eps(T))

            # 4c. Generic callable densities without defaults retain explicit parameters
            L_generic = (u_g, v_g, w_g, pr) -> (v_g^2 - pr.c^2 * w_g^2) / 2
            lt_gen = covariant_legendre_transform(L_generic; params = (c = c_w,))
            @test lt_gen.hamiltonian.params == (c = c_w,)
            zg = T[T(0.3), T(0.7), T(-0.4)]
            Sg_ref = zg[2]^2 / 2 - zg[3]^2 / (2 * c_w^2)
            gg_ref = T[zero(T), zg[2], -zg[3] / c_w ^ 2]
            Sg_got = lt_gen.hamiltonian(zg, (c = c_w,))
            gg_got = gradient_S(lt_gen.hamiltonian, zg, (c = c_w,))
            assert_no_upcast(Sg_got, T)
            assert_no_upcast(gg_got, T)
            @test isapprox(Sg_got, Sg_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
            @test isapprox(gg_got, gg_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
            lt_gen_pair = covariant_legendre_transform(L_generic; params = [:c => c_w])
            @test lt_gen_pair.hamiltonian.params == (c = c_w,)
            lt_gen_nop = covariant_legendre_transform(
                (u_g, v_g, w_g, pr) -> (v_g^2 - w_g^2) / 2; T = T)
            @test lt_gen_nop.hamiltonian.params == NamedTuple()
            lag_pf = LagrangianPDEProblem(_ParamFreeWaveDensity();
                D = 1,
                ics_function = (xg_p, pr) -> (
                    u = zeros(T, length(xg_p), 1),
                    v = zeros(T, length(xg_p), 1),
                    w = zeros(T, length(xg_p), 1)
                ),
                bcs_function = (t, pr) -> (
                    left = (u = T[zero(T)], v = T[zero(T)], w = T[zero(T)]),
                    right = (u = T[zero(T)], v = T[zero(T)], w = T[zero(T)])
                ),
                timespan = (zero(T), one(T)),
                timestep = T(0.25),
                xspan = (zero(T), one(T)),
                xstep = T(0.25),
                params = (c = c_w,))
            ms_pf = multisymplectic_problem(lag_pf; bc = :dirichlet)
            @test ms_pf isa MultisymplecticPDEProblem{T}
            @test ms_pf.params == (c = c_w,)
            @test isapprox(ms_pf.hamiltonian(zg, ms_pf.params), Sg_ref;
                rtol = 8 * eps(T), atol = 8 * eps(T))

            # 5. multisymplectic_problem(::LagrangianPDEProblem) conversion + PDE equivalence
            lag_pvw = PeriodicVectorWave.problem(; T = T, xstep = 2 * T(π) / 16)
            ms_pvw = multisymplectic_problem(lag_pvw; bc = :periodic)
            @test ms_pvw isa MultisymplecticPDEProblem{T}
            @test eltype(ms_pvw.ics) === T
            t_test, x_test = T(0.37), T(1.23)
            z_pt = ms_pvw.solutions(t_test, x_test, ms_pvw.params)
            assert_no_upcast(z_pt, T)
            @test length(z_pt) == 6
            # Compare against hand-written (u, v, w) -> (u, v, -c^2 w)
            u_e = lag_pvw.solutions.u(t_test, x_test, lag_pvw.params)
            v_e = lag_pvw.solutions.v(t_test, x_test, lag_pvw.params)
            w_e = lag_pvw.solutions.w(t_test, x_test, lag_pvw.params)
            z_ref = T[u_e[1], u_e[2], v_e[1], v_e[2],
                -lag_pvw.params.c ^ 2 * w_e[1], -lag_pvw.params.c ^ 2 * w_e[2]]
            @test isapprox(z_pt, z_ref; rtol = 8 * eps(T), atol = 8 * eps(T))
            # Grid call shape
            xg = collect(xgrid(ms_pvw))
            z_grid = ms_pvw.solutions(t_test, xg, ms_pvw.params)
            assert_no_upcast(z_grid, T)
            @test length(z_grid) == 6 * length(xg)
            if T === Float32
                wp_ms_f32 = Wave.multisymplectic_problem(; T = Float32, bc = :periodic,
                    xstep = 0.25f0)
                p_wide = (c = 0.7, A1 = 0.8, A2 = 0.3, B1 = 0.5, B2 = 0.2, l = 1.7)
                xg_w = collect(xgrid(wp_ms_f32))
                z_mix = wp_ms_f32.solutions(0.37f0, 0.23f0, p_wide)
                z_ref64 = wp_ms_f32.solutions(Float64(0.37f0), Float64(0.23f0), p_wide)
                @test eltype(z_mix) === Float64
                @test isapprox(z_mix, z_ref64; rtol = 8 * eps(Float64), atol = 8 *
                                                                               eps(Float64))
                @test eltype(wp_ms_f32.solutions(0.37f0, xg_w, p_wide)) === Float64
                res_mix = local_conservation_residuals(
                    wp_ms_f32, wp_ms_f32.solutions, 0.2f0, 0.3f0; params = p_wide)
                @test abs(res_mix.energy) ≤ 64 * eps(Float64)
                @test abs(res_mix.momentum) ≤ 64 * eps(Float64)
            end
            # PDE residual K z_t + L z_x - ∇S(z) = 0
            zt = ForwardDiff.derivative(
                τ -> ms_pvw.solutions(τ, x_test, ms_pvw.params), t_test)
            zx = ForwardDiff.derivative(
                ξ -> ms_pvw.solutions(t_test, ξ, ms_pvw.params), x_test)
            pde_res = ms_pvw.K * zt + ms_pvw.L * zx -
                      gradient_S(ms_pvw.hamiltonian, z_pt, ms_pvw.params)
            @test norm(pde_res, Inf) ≤ 8 * eps(T) * max(one(T), norm(z_pt, Inf))

            # Spatially varying :x-dependent LagrangianPDEProblem conversion (ics, bcs, solutions)
            u_x, v_x, w_x, c_x, x_sym = Symbolics.variable(:u), Symbolics.variable(:v),
            Symbolics.variable(:w), Symbolics.variable(:c), Symbolics.variable(:x)
            d_xvar = LagrangianDensity(
                (v_x^2 - (1 + x_sym) * c_x^2 * w_x^2) / 2, u_x, v_x, w_x;
                params = (c = T(0.7), x = zero(T)))
            xa_x, xb_x = T(0.2), T(1.3)
            u_xsol = (t, x, pr) -> sin(x + t)
            v_xsol = (t, x, pr) -> cos(x + t)
            w_xsol = (t, x, pr) -> cos(x + t)
            s_xvar = (u = field_exact(u_xsol, 1), v = field_exact(v_xsol, 1),
                w = field_exact(w_xsol, 1))
            lag_xvar = LagrangianPDEProblem(d_xvar;
                D = 1,
                ics_function = (xg_l, pr) -> field_initial_data(
                    s_xvar, xg_l, pr, 1, zero(T)),
                bcs_function = (t, pr) -> field_side_data(s_xvar, t, pr, 1, (xa_x, xb_x)),
                solutions = s_xvar,
                timespan = (zero(T), one(T)),
                timestep = T(0.25),
                xspan = (xa_x, xb_x),
                xstep = (xb_x - xa_x) / 4,
                params = (c = T(0.7), x = zero(T)))
            ms_xvar = multisymplectic_problem(lag_xvar; bc = :dirichlet)
            xg_xv = collect(xgrid(ms_xvar))
            for (j, xj) in enumerate(xg_xv)
                π_exp = -(one(T) + xj) * ms_xvar.params.c^2 * cos(xj)
                @test isapprox(ms_xvar.ics[j, 3], π_exp; rtol = 8 * eps(T), atol = 8 *
                                                                                   eps(T))
            end
            bcs_xv = ms_xvar.bcs_function(T(0.3), ms_xvar.params)
            @test isapprox(
                bcs_xv.left[3], -(one(T) + xa_x) * ms_xvar.params.c^2 * cos(xa_x + T(0.3));
                rtol = 8 * eps(T), atol = 8 * eps(T))
            @test isapprox(
                bcs_xv.right[3], -(one(T) + xb_x) * ms_xvar.params.c^2 * cos(xb_x + T(0.3));
                rtol = 8 * eps(T), atol = 8 * eps(T))
            z_xv_pt = ms_xvar.solutions(T(0.3), T(0.75), ms_xvar.params)
            @test isapprox(z_xv_pt[3],
                -(one(T) + T(0.75)) * ms_xvar.params.c^2 * cos(T(0.75) + T(0.3));
                rtol = 8 * eps(T), atol = 8 * eps(T))
            # ForwardDiff through :x-dependent converted solutions and local_conservation_residuals
            dz_dx_xv = ForwardDiff.derivative(
                ξ -> ms_xvar.solutions(T(0.3), ξ, ms_xvar.params), T(0.75))
            dπ_dx_exp = -ms_xvar.params.c^2 * cos(T(0.75) + T(0.3)) +
                        (one(T) + T(0.75)) * ms_xvar.params.c^2 * sin(T(0.75) + T(0.3))
            assert_no_upcast(dz_dx_xv, T)
            @test isapprox(dz_dx_xv[3], dπ_dx_exp; rtol = 16 * eps(T), atol = 16 * eps(T))
            res_xv = local_conservation_residuals(
                ms_xvar, ms_xvar.solutions, T(0.3), T(0.75))
            assert_no_upcast(res_xv.energy, T)
            assert_no_upcast(res_xv.momentum, T)
            @test isfinite(res_xv.energy) && isfinite(res_xv.momentum)
            if T === Float32
                x_wide = 0.7
                z_xv_wide = ms_xvar.solutions(0.3f0, x_wide, ms_xvar.params)
                @test eltype(z_xv_wide) === Float64
                π_wide_ref = -(1.0 + x_wide) * Float64(ms_xvar.params.c^2) *
                             cos(x_wide + Float64(0.3f0))
                @test isapprox(z_xv_wide[3], π_wide_ref; rtol = 8 * eps(Float64))
            end
            z_xv_grid = ms_xvar.solutions(T(0.3), xg_xv, ms_xvar.params)
            for (j, xj) in enumerate(xg_xv)
                @test isapprox(z_xv_grid[2 * length(xg_xv) + j],
                    -(one(T) + xj) * ms_xvar.params.c^2 * cos(xj + T(0.3));
                    rtol = 8 * eps(T), atol = 8 * eps(T))
            end
            if T === Float64
                ms_ll = multisymplectic_problem(LinearLayer.problem(; xstep = 0.25); bc = :dirichlet)
                @test ms_ll isa MultisymplecticPDEProblem{Float64}
            end
            if T === Float32
                # Heterogeneous (Float32, Float64) momenta across D = 2 components promote without narrowing
                d_het = _HetMomentumDensity()
                s_het = (
                    u = (t, x, pr) -> x isa AbstractVector ? fill(0.1f0, 2 * length(x)) :
                                      (0.1f0, 0.2f0),
                    v = (t, x, pr) -> x isa AbstractVector ?
                                      vcat(fill(0.3f0, length(x)), fill(0.7, length(x))) :
                                      (0.3f0, 0.7),
                    w = (t, x, pr) -> x isa AbstractVector ?
                                      vcat(fill(0.4f0, length(x)), fill(0.9, length(x))) :
                                      (0.4f0, 0.9)
                )
                lag_het = LagrangianPDEProblem(d_het;
                    D = 2,
                    ics_function = (xg_h, pr) -> (
                        u = zeros(Float32, length(xg_h), 2),
                        v = zeros(Float32, length(xg_h), 2),
                        w = zeros(Float32, length(xg_h), 2)
                    ),
                    bcs_function = (t, pr) -> (
                        left = (u = Float32[0, 0], v = Float32[0, 0], w = Float32[0, 0]),
                        right = (u = Float32[0, 0], v = Float32[0, 0], w = Float32[0, 0])
                    ),
                    solutions = s_het,
                    timespan = (0.0f0, 1.0f0),
                    timestep = 0.25f0,
                    xspan = (0.0f0, 1.0f0),
                    xstep = 0.25f0,
                    params = NamedTuple())
                ms_het = multisymplectic_problem(lag_het; bc = :periodic)
                z_het_pt = ms_het.solutions(0.2f0, 0.5f0, ms_het.params)
                @test eltype(z_het_pt) === Float64
                @test z_het_pt[4] === 0.7
                @test z_het_pt[6] === -0.9
                xg_het = collect(xgrid(ms_het))
                z_het_grid = ms_het.solutions(0.2f0, xg_het, ms_het.params)
                @test eltype(z_het_grid) === Float64
                @test z_het_grid[3 * length(xg_het) + 1] === 0.7
                @test z_het_grid[5 * length(xg_het) + 1] === -0.9

                # VectorWave.VectorDensity preserves mixed Float32 u + Float64 (v, w) across
                # scalar solutions, grid solutions, and Dirichlet boundary callbacks
                dv_mix = VectorWave.vector_density(; params = (c = 0.5f0,), D = 2, β = 0.3f0)
                s_vw_mix = (
                    u = (t, x, pr) -> x isa AbstractVector ? fill(0.1f0, 2 * length(x)) :
                                      Float32[0.1f0, 0.2f0],
                    v = (t, x, pr) -> x isa AbstractVector ?
                                      vcat(fill(0.3f0, length(x)), fill(0.7, length(x))) :
                                      (0.3f0, 0.7),
                    w = (t, x, pr) -> x isa AbstractVector ?
                                      vcat(fill(0.4f0, length(x)), fill(0.9, length(x))) :
                                      (0.4f0, 0.9)
                )
                lag_vw_mix = LagrangianPDEProblem(dv_mix;
                    D = 2,
                    ics_function = (xg_m, pr) -> (
                        u = zeros(Float32, length(xg_m), 2),
                        v = zeros(Float32, length(xg_m), 2),
                        w = zeros(Float32, length(xg_m), 2)
                    ),
                    bcs_function = (t, pr) -> (
                        left = (
                            u = Float32[0.1f0, 0.2f0], v = (0.3f0, 0.7), w = (0.4f0, 0.9)),
                        right = (
                            u = Float32[0.1f0, 0.2f0], v = (0.3f0, 0.7), w = (0.4f0, 0.9))
                    ),
                    solutions = s_vw_mix,
                    timespan = (0.0f0, 1.0f0),
                    timestep = 0.25f0,
                    xspan = (0.0f0, 1.0f0),
                    xstep = 0.25f0,
                    params = (c = 0.5f0,))
                ms_vw_mix = multisymplectic_problem(lag_vw_mix; bc = :dirichlet)
                z_vw_pt = ms_vw_mix.solutions(0.2f0, 0.5f0, ms_vw_mix.params)
                @test eltype(z_vw_pt) === Float64
                @test z_vw_pt[4] === 0.7
                @test z_vw_pt[6] === -0.225
                xg_vw_m = collect(xgrid(ms_vw_mix))
                z_vw_grid = ms_vw_mix.solutions(0.2f0, xg_vw_m, ms_vw_mix.params)
                @test eltype(z_vw_grid) === Float64
                @test z_vw_grid[3 * length(xg_vw_m) + 1] === 0.7
                @test z_vw_grid[5 * length(xg_vw_m) + 1] === -0.225
                bcs_vw_m = ms_vw_mix.bcs_function(0.2f0, ms_vw_mix.params)
                @test eltype(bcs_vw_m.left) === Float64
                @test bcs_vw_m.left[4] === 0.7
                @test bcs_vw_m.left[6] === -0.225
                @test bcs_vw_m.right[4] === 0.7
                @test bcs_vw_m.right[6] === -0.225
            end

            # Forced LagrangianPDEProblem conversion preserves -f sign in u-row (D = 1 and D = 2)
            lag_w = Wave.problem(; T = T, xstep = T(0.25))
            lag_forced = LagrangianPDEProblem(lag_w.density;
                D = 1,
                ics_function = lag_w.ics_function,
                bcs_function = lag_w.bcs_function,
                solutions = nothing,
                timespan = lag_w.timespan,
                timestep = lag_w.timestep,
                xspan = lag_w.xspan,
                xstep = lag_w.xstep,
                params = lag_w.params,
                forcing = (t, x, pr) -> T(1.25))
            ms_forced = multisymplectic_problem(lag_forced; bc = :dirichlet)
            f_val = ms_forced.forcing(zero(T), zero(T), ms_forced.params)
            assert_no_upcast(f_val, T)
            @test f_val == T[-T(1.25), zero(T), zero(T)]

            lag_vw2 = VectorWave.problem(; T = T, xstep = T(0.25))
            lag_forced2 = LagrangianPDEProblem(lag_vw2.density;
                D = 2,
                ics_function = lag_vw2.ics_function,
                bcs_function = lag_vw2.bcs_function,
                solutions = nothing,
                timespan = lag_vw2.timespan,
                timestep = lag_vw2.timestep,
                xspan = lag_vw2.xspan,
                xstep = lag_vw2.xstep,
                params = lag_vw2.params,
                forcing = (t, x, pr) -> T[T(1.25), T(-0.75)])
            ms_forced2 = multisymplectic_problem(lag_forced2; bc = :dirichlet)
            f_val2 = ms_forced2.forcing(zero(T), zero(T), ms_forced2.params)
            assert_no_upcast(f_val2, T)
            @test f_val2 == T[-T(1.25), T(0.75), zero(T), zero(T), zero(T), zero(T)]
        end

        @testset "Degenerate, non-affine, and invalid Legendre transform inputs refused" begin
            u, v, w = Symbolics.variable(:u), Symbolics.variable(:v),
            Symbolics.variable(:w)

            # LinearTransport (D = 1 fails symbolic evaluation; D = 2 is symbolically singular)
            @test_throws r"^ArgumentError: covariant Legendre transform:.*cannot symbolically evaluate" covariant_legendre_transform(
                LinearTransport.density())
            @test_throws r"^ArgumentError: covariant Legendre transform:.*symbolically singular" covariant_legendre_transform(
                LinearTransport.density(), 2)

            # Wave with c = 0 (numeric singular across precisions)
            for T in (Float64, Float32, BigFloat)
                @test_throws r"^ArgumentError: covariant Legendre transform:.*numerically singular" covariant_legendre_transform(
                    Wave.density(; params = (c = zero(T),)))
            end

            # L = v^2 / 2 (symbolic singular: ∂L/∂w = 0)
            d_sing = LagrangianDensity(v^2 / 2, u, v, w)
            @test_throws r"^ArgumentError: covariant Legendre transform:.*symbolically singular" covariant_legendre_transform(
                d_sing)

            # L = u^2 * v^2 / 2 - w^2 / 2 (numerically singular at u = 0)
            d_u0 = LagrangianDensity(u^2 * v^2 / 2 - w^2 / 2, u, v, w)
            @test_throws r"^ArgumentError: covariant Legendre transform:.*u = 0" covariant_legendre_transform(
                d_u0)

            # L = v^4 / 4 - w^2 / 2 (non-affine in v)
            d_nonaff = LagrangianDensity(v^4 / 4 - w^2 / 2, u, v, w)
            @test_throws r"^ArgumentError: covariant Legendre transform:.*not affine" covariant_legendre_transform(
                d_nonaff)

            # Non-NamedTuple params must be normalized (not silently ignored) or refused
            for bad_params in (Dict(:c => 0.0), [:c => 0.0])
                @test_throws r"^ArgumentError: covariant Legendre transform:.*numerically singular" covariant_legendre_transform(
                    Wave.density(; params = (c = 0.5,)); params = bad_params)
            end
            @test_throws r"^ArgumentError: covariant Legendre transform:" covariant_legendre_transform(
                Wave.density(; params = (c = 0.5,)); params = "bad")
            lt_pair = covariant_legendre_transform(
                Wave.density(; params = (c = 0.5,)); params = [:c => 0.7])
            @test lt_pair.hamiltonian.params == (c = 0.7,)

            # Non-concrete T, Bool/non-finite params, and T = Float32 default-param typing
            @test_throws r"^ArgumentError: covariant Legendre transform:.*concrete" covariant_legendre_transform(
                Wave.density(; params = (c = 0.5,)); T = AbstractFloat)
            @test_throws r"^ArgumentError: covariant Legendre transform:.*Bool" covariant_legendre_transform(
                Wave.density(; params = (c = 0.5,)); params = (c = true,))
            @test_throws r"^ArgumentError: covariant Legendre transform:.*Dual" covariant_legendre_transform(
                Wave.density(; params = (c = 0.5,)); params = (c = ForwardDiff.Dual(0.5, 1.0),))
            @test_throws r"^ArgumentError: covariant Legendre transform: parameter values must be finite in Float64, got NaN$" covariant_legendre_transform(
                Wave.density(; params = (c = 0.5,)); params = (c = NaN,))

            # Density with c-independent (v, w) Hessian so _check_numeric_hessian_invertible
            # cannot shadow the parameter finiteness check (NaN, Inf, Float32 overflow)
            c_s = Symbolics.variable(:c)
            d_const_hess = LagrangianDensity(
                v^2 / 2 - w^2 / 2 + c_s * u^2 / 2, u, v, w; params = (c = 0.5,))
            lt_const = covariant_legendre_transform(d_const_hess; params = (c = 0.5,))
            @test lt_const.hamiltonian.params == (c = 0.5,)
            @test_throws r"^ArgumentError: covariant Legendre transform: parameter values must be finite in Float64, got NaN$" covariant_legendre_transform(
                d_const_hess; params = (c = NaN,))
            @test_throws r"^ArgumentError: covariant Legendre transform: parameter values must be finite in Float64, got Inf$" covariant_legendre_transform(
                d_const_hess; params = (c = Inf,))
            @test_throws r"^ArgumentError: covariant Legendre transform: parameter values must be finite in Float32, got 1\.0e40$" covariant_legendre_transform(
                d_const_hess; params = (c = 1e40,), T = Float32)
            lt32 = covariant_legendre_transform(Wave.density(; params = (c = 0.5,)), 1; T = Float32)
            @test eltype(lt32.K) === Float32
            @test typeof(lt32.hamiltonian.params.c) === Float32
            @test typeof(lt32.hamiltonian(Float32[0.1, 0.2, 0.3])) === Float32
        end
    end

    @testset "Example module constructors (Wave, SineGordon, VectorWave, PeriodicVectorWave)" begin
        @testset "Precision T = $T" for T in (Float64, Float32, BigFloat)
            # 1. Wave.periodic_problem and Wave.multisymplectic_problem
            p_wave = (c = T(0.7), A1 = T(0.8), A2 = T(0.3), B1 = T(0.5), B2 = T(0.2),
                l = T(2.3))
            wp_lag = Wave.periodic_problem(;
                T = T, params = p_wave, xspan = (zero(T), p_wave.l), xstep = p_wave.l / 16)
            @test wp_lag isa LagrangianPDEProblem{T}
            @test datatype(wp_lag) === T
            t0 = T(0.41)
            @test isapprox(wp_lag.solutions.u(t0, zero(T), wp_lag.params),
                wp_lag.solutions.u(t0, p_wave.l, wp_lag.params);
                rtol = 16 * eps(T), atol = 16 * eps(T))
            @test isapprox(wp_lag.solutions.v(t0, zero(T), wp_lag.params),
                wp_lag.solutions.v(t0, p_wave.l, wp_lag.params);
                rtol = 16 * eps(T), atol = 16 * eps(T))
            @test isapprox(wp_lag.solutions.w(t0, zero(T), wp_lag.params),
                wp_lag.solutions.w(t0, p_wave.l, wp_lag.params);
                rtol = 16 * eps(T), atol = 16 * eps(T))

            wp_ms = Wave.multisymplectic_problem(;
                T = T, bc = :periodic, params = p_wave,
                xspan = (zero(T), p_wave.l), xstep = p_wave.l / 16)
            @test wp_ms isa MultisymplecticPDEProblem{T}
            @test is_periodic(wp_ms)
            @test isapprox(wp_ms.solutions(t0, zero(T), wp_ms.params),
                wp_ms.solutions(t0, p_wave.l, wp_ms.params);
                rtol = 16 * eps(T), atol = 16 * eps(T))

            wd_ms = Wave.multisymplectic_problem(;
                T = T, bc = :dirichlet, params = p_wave,
                xspan = (zero(T), p_wave.l), xstep = p_wave.l / 16)
            @test wd_ms isa MultisymplecticPDEProblem{T}
            @test spatial_bc(wd_ms) === :dirichlet

            for prob in (wp_ms, wd_ms)
                xi = T(0.73)
                z = prob.solutions(t0, xi, prob.params)
                assert_no_upcast(z, T)
                zt = ForwardDiff.derivative(τ -> prob.solutions(τ, xi, prob.params), t0)
                zx = ForwardDiff.derivative(ξ -> prob.solutions(t0, ξ, prob.params), xi)
                res = prob.K * zt + prob.L * zx -
                      gradient_S(prob.hamiltonian, z, prob.params)
                @test norm(res, Inf) ≤ 16 * eps(T) * max(one(T), norm(z, Inf))
            end

            # 2. SineGordon.periodic_problem and SineGordon.multisymplectic_problem
            # Periodic works without lorentz_factor (even when c * velocity^2 >= 1)
            sg_bad_kink = (c = T(4.0), velocity = T(2.0))
            sgp_lag = SineGordon.periodic_problem(;
                T = T, params = sg_bad_kink, xspan = (zero(T), T(2)), xstep = T(0.125))
            @test sgp_lag isa LagrangianPDEProblem{T}
            @test sgp_lag.solutions === nothing
            @test isapprox(sgp_lag.ics.u[1, :], sgp_lag.ics.u[end, :];
                rtol = 16 * eps(T), atol = 16 * eps(T))
            @test isapprox(sgp_lag.ics.w[1, :], sgp_lag.ics.w[end, :];
                rtol = 16 * eps(T), atol = 16 * eps(T))

            sgp_ms = SineGordon.multisymplectic_problem(;
                T = T, bc = :periodic, params = (c = T(4.0),),
                xspan = (zero(T), T(2)), xstep = T(0.125))
            @test sgp_ms isa MultisymplecticPDEProblem{T}
            @test is_periodic(sgp_ms)
            @test sgp_ms.solutions === nothing

            sgd_ms = SineGordon.multisymplectic_problem(;
                T = T, bc = :dirichlet, xstep = T(0.125))
            @test sgd_ms isa MultisymplecticPDEProblem{T}
            @test spatial_bc(sgd_ms) === :dirichlet
            z_sg = sgd_ms.solutions(T(0.4), T(0.35), sgd_ms.params)
            assert_no_upcast(z_sg, T)
            zt_sg = ForwardDiff.derivative(
                τ -> sgd_ms.solutions(τ, T(0.35), sgd_ms.params), T(0.4))
            zx_sg = ForwardDiff.derivative(
                ξ -> sgd_ms.solutions(T(0.4), ξ, sgd_ms.params), T(0.35))
            res_sg = sgd_ms.K * zt_sg + sgd_ms.L * zx_sg -
                     gradient_S(sgd_ms.hamiltonian, z_sg, sgd_ms.params)
            @test norm(res_sg, Inf) ≤ 16 * eps(T) * max(one(T), norm(z_sg, Inf))

            # 3. VectorWave.multisymplectic_problem (uncoupled and coupled)
            for bc in (:dirichlet, :periodic)
                vw_unc = VectorWave.multisymplectic_problem(;
                    T = T, bc = bc, xstep = T(0.125))
                @test vw_unc isa MultisymplecticPDEProblem{T}
                @test components(vw_unc) == 2 && state_dim(vw_unc) == 6
                @test vw_unc.solutions !== nothing
                zv = vw_unc.solutions(T(0.3), T(0.41), vw_unc.params)
                assert_no_upcast(zv, T)
                ztv = ForwardDiff.derivative(
                    τ -> vw_unc.solutions(τ, T(0.41), vw_unc.params), T(0.3))
                zxv = ForwardDiff.derivative(
                    ξ -> vw_unc.solutions(T(0.3), ξ, vw_unc.params), T(0.41))
                res_v = vw_unc.K * ztv + vw_unc.L * zxv -
                        gradient_S(vw_unc.hamiltonian, zv, vw_unc.params)
                @test norm(res_v, Inf) ≤ 16 * eps(T) * max(one(T), norm(zv, Inf))
            end

            vw_coup = VectorWave.multisymplectic_problem(;
                T = T, bc = :periodic, m = T(0.4), β = T(0.5), xstep = T(0.125))
            @test vw_coup isa MultisymplecticPDEProblem{T}
            @test vw_coup.solutions === nothing
            vw_mass = VectorWave.multisymplectic_problem(;
                T = T, m = T(0.4), xstep = T(0.125))
            @test vw_mass.solutions === nothing

            # 4. PeriodicVectorWave.multisymplectic_problem
            pvw_ms = PeriodicVectorWave.multisymplectic_problem(;
                T = T, xstep = 2 * T(π) / 16)
            @test pvw_ms isa MultisymplecticPDEProblem{T}
            @test is_periodic(pvw_ms) && components(pvw_ms) == 2 && state_dim(pvw_ms) == 6
            zp = pvw_ms.solutions(T(0.5), T(1.1), pvw_ms.params)
            assert_no_upcast(zp, T)
            @test isapprox(pvw_ms.solutions(T(0.5), zero(T), pvw_ms.params),
                pvw_ms.solutions(T(0.5), 2 * T(π), pvw_ms.params);
                rtol = 16 * eps(T), atol = 16 * eps(T))
            ztp = ForwardDiff.derivative(
                τ -> pvw_ms.solutions(τ, T(1.1), pvw_ms.params), T(0.5))
            zxp = ForwardDiff.derivative(
                ξ -> pvw_ms.solutions(T(0.5), ξ, pvw_ms.params), T(1.1))
            res_p = pvw_ms.K * ztp + pvw_ms.L * zxp -
                    gradient_S(pvw_ms.hamiltonian, zp, pvw_ms.params)
            @test norm(res_p, Inf) ≤ 16 * eps(T) * max(one(T), norm(zp, Inf))
        end

        @testset "Parameter validation on example constructors" begin
            @test_throws r"^ArgumentError:.*kink needs" SineGordon.multisymplectic_problem(;
                bc = :dirichlet, params = (c = 4.0, velocity = 0.5))
            @test_throws r"^ArgumentError:.*velocity" SineGordon.multisymplectic_problem(;
                bc = :dirichlet, params = (c = 4.0,))
            @test_throws r"^ArgumentError:.*Bool" SineGordon.periodic_problem(;
                params = (c = true,))
            @test_throws r"^ArgumentError:.*real" SineGordon.periodic_problem(;
                params = (c = ForwardDiff.Dual(4.0, 1.0),))
            @test_throws r"^ArgumentError:.*real" SineGordon.multisymplectic_problem(;
                params = (c = ForwardDiff.Dual(4.0, 1.0),))
            @test_throws r"^ArgumentError:.*Bool" Wave.periodic_problem(;
                params = merge(Wave.default_parameters(), (c = true,)))
            # Non-real / Bool / Dual params.l with default xspan must throw ArgumentError (not MethodError)
            for bad_l in ("bad", true, ForwardDiff.Dual(1.0, 1.0), NaN)
                @test_throws r"^ArgumentError: Wave\.periodic_problem:" Wave.periodic_problem(;
                    params = merge(Wave.default_parameters(), (l = bad_l,)))
                @test_throws r"^ArgumentError: Wave\.multisymplectic_problem:" Wave.multisymplectic_problem(;
                    params = merge(Wave.default_parameters(), (l = bad_l,)))
                @test_throws r"^ArgumentError: VectorWave\.multisymplectic_problem:" VectorWave.multisymplectic_problem(;
                    params = merge(VectorWave.default_parameters(), (l = bad_l,)))
            end
            # Periodic wave constructors validate xspan width against params.l while allowing shifted/multi-period intervals
            for bad_xsp in ((0.0, 0.25), (0.0, 0.75), (0.2, 0.7))
                @test_throws r"^ArgumentError: Wave\.periodic_problem:.*xspan width" Wave.periodic_problem(;
                    xspan = bad_xsp, xstep = 0.125)
                @test_throws r"^ArgumentError: Wave\.periodic_problem:.*xspan width" Wave.multisymplectic_problem(;
                    bc = :periodic, xspan = bad_xsp, xstep = 0.125)
                @test_throws r"^ArgumentError: VectorWave\.multisymplectic_problem:.*xspan width" VectorWave.multisymplectic_problem(;
                    bc = :periodic, xspan = bad_xsp, xstep = 0.125)
            end
            for bad_pos_l in (0.0, -1.0)
                @test_throws r"^ArgumentError: Wave\.periodic_problem:.*positive" Wave.periodic_problem(;
                    params = merge(Wave.default_parameters(), (l = bad_pos_l,)),
                    xspan = (0.0, 1.0), xstep = 0.25)
                @test_throws r"^ArgumentError: VectorWave\.multisymplectic_problem:.*positive" VectorWave.multisymplectic_problem(;
                    bc = :periodic,
                    params = merge(VectorWave.default_parameters(), (l = bad_pos_l,)),
                    xspan = (0.0, 1.0), xstep = 0.25)
            end
            for (xsp_ok, l_ok, dx_ok) in (
                ((0.2, 1.2), 1.0, 0.125),
                ((0.1, 0.4), 0.3, 0.075),
                ((-0.5, 1.5), 1.0, 0.25)
            )
                pw_ok = merge(Wave.default_parameters(), (l = l_ok,))
                wp_sh = Wave.periodic_problem(;
                    params = pw_ok, xspan = xsp_ok, xstep = dx_ok)
                @test isapprox(wp_sh.solutions.u(0.3, xsp_ok[1], wp_sh.params),
                    wp_sh.solutions.u(0.3, xsp_ok[2], wp_sh.params);
                    rtol = 16 * eps(Float64), atol = 16 * eps(Float64))
                wp_ms_sh = Wave.multisymplectic_problem(;
                    bc = :periodic, params = pw_ok, xspan = xsp_ok, xstep = dx_ok)
                @test isapprox(wp_ms_sh.solutions(0.3, xsp_ok[1], wp_ms_sh.params),
                    wp_ms_sh.solutions(0.3, xsp_ok[2], wp_ms_sh.params);
                    rtol = 16 * eps(Float64), atol = 16 * eps(Float64))
                pvw_ok = merge(VectorWave.default_parameters(), (l = l_ok,))
                vw_ms_sh = VectorWave.multisymplectic_problem(;
                    bc = :periodic, params = pvw_ok, xspan = xsp_ok, xstep = dx_ok)
                @test isapprox(vw_ms_sh.solutions(0.3, xsp_ok[1], vw_ms_sh.params),
                    vw_ms_sh.solutions(0.3, xsp_ok[2], vw_ms_sh.params);
                    rtol = 16 * eps(Float64), atol = 16 * eps(Float64))
            end
            # Dirichlet wave constructors keep subintervals valid
            @test Wave.multisymplectic_problem(;
                bc = :dirichlet, xspan = (0.0, 0.25), xstep = 0.125) isa
                  MultisymplecticPDEProblem{Float64}
            @test VectorWave.multisymplectic_problem(;
                bc = :dirichlet, xspan = (0.0, 0.25), xstep = 0.125) isa
                  MultisymplecticPDEProblem{Float64}
            @test_throws r"^ArgumentError:.*integer wave number" PeriodicVectorWave.multisymplectic_problem(;
                params = (c = 0.5, m = 0.5, β = 1.0, a = 0.5, k = 1.5))
            @test_throws r"^ArgumentError:.*c²k²" PeriodicVectorWave.multisymplectic_problem(;
                params = (c = 0.0, m = 0.0, β = -1.0, a = 0.5, k = 1))
            for bad_p in (
                (c = true, m = 0.5, β = 1.0, a = 0.5, k = 1),
                (c = 0.5, m = 0.5, β = 1.0, a = 0.5, k = true),
                (c = NaN, m = 0.5, β = 1.0, a = 0.5, k = 1),
                (c = Inf, m = 0.5, β = 1.0, a = 0.5, k = 1),
                (c = "bad", m = 0.5, β = 1.0, a = 0.5, k = 1),
                (c = ForwardDiff.Dual(0.5, 1.0), m = 0.5, β = 1.0, a = 0.5, k = 1)
            )
                @test_throws r"^ArgumentError: PeriodicVectorWave\.multisymplectic_problem:" PeriodicVectorWave.multisymplectic_problem(;
                    params = bad_p, xstep = 2π / 16)
            end
            @test_throws r"^ArgumentError:.*one amplitude per component" VectorWave.multisymplectic_problem(;
                params = (c = 0.5, l = 1.0, A1 = (0.8, 0.8), A2 = (0.0,),
                B1 = (0.8, 0.0), B2 = (0.0, 0.0)))
            for (kw, val) in ((:m, NaN), (:m, Inf), (:m, true), (:m, "bad"),
                (:m, ForwardDiff.Dual(0.1, 1.0)),
                (:β, NaN), (:β, Inf), (:β, true), (:β, "bad"),
                (:β, ForwardDiff.Dual(0.1, 1.0)))
                @test_throws r"^ArgumentError: VectorWave\.multisymplectic_problem:" VectorWave.multisymplectic_problem(;
                    NamedTuple{(kw,)}((val,))..., xstep = 0.25)
            end
            # Wave.periodic_solution_u/v/w keep Float32 for 2-arg calls and preserve
            # Float64 params when explicit 3-arg Float64 params are passed
            p64 = (c = 0.7, A1 = 0.8, A2 = 0.3, B1 = 0.5, B2 = 0.2, l = 1.7)
            p32_def = convert_parameters(Float32, Wave.default_parameters())
            for fn in (Wave.periodic_solution_u, Wave.periodic_solution_v,
                Wave.periodic_solution_w)
                v_f32 = @inferred fn(0.37f0, 0.23f0)
                @test v_f32 isa Float32
                @test v_f32 === fn(0.37f0, 0.23f0, p32_def)
                v_f64_def = @inferred fn(0.37, 0.23)
                @test v_f64_def isa Float64
                v_f64_at_f32 = @inferred fn(Float64(0.37f0), Float64(0.23f0))
                @test v_f64_at_f32 isa Float64
                @test isapprox(v_f32, v_f64_at_f32; rtol = 8 * eps(Float32),
                    atol = 8 * eps(Float32))
                v_int = @inferred fn(0, 1)
                @test v_int isa Float64
                @test v_int === fn(0.0, 1.0)
                v_f32_f64 = @inferred fn(0.37f0, 0.23)
                @test v_f32_f64 isa Float64
                @test v_f32_f64 === fn(Float64(0.37f0), 0.23)
                v_f64_f32 = @inferred fn(0.37, 0.23f0)
                @test v_f64_f32 isa Float64
                @test v_f64_f32 === fn(0.37, Float64(0.23f0))
                v_mix = fn(0.37f0, 0.23f0, p64)
                v_64 = fn(Float64(0.37f0), Float64(0.23f0), p64)
                @test v_mix isa Float64
                @test isapprox(v_mix, v_64; rtol = 8 * eps(Float64), atol = 8 *
                                                                            eps(Float64))
            end
        end
    end

    @testset "Local conservation-law diagnostics" begin
        # Independent generic closed forms for tangent solutions via ForwardDiff on parameters
        # (avoiding convert_parameters narrowing Dual parameter perturbations).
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

        @testset "All three local laws at round-off in $T" for T in (
            Float64, Float32, BigFloat)
            # 1. Wave periodic (non-unit parameters)
            pw = (c = T(0.7), A1 = T(0.8), A2 = T(0.3), B1 = T(0.5), B2 = T(0.2),
                l = T(1.7))
            wp = Wave.multisymplectic_problem(;
                T = T, bc = :periodic, params = pw,
                xspan = (zero(T), pw.l), xstep = pw.l / 32)
            # Linear PDE: two independent exact wave modes form a nontrivial tangent pair
            pw_u = merge(pw, (A1 = one(T), A2 = zero(T), B1 = zero(T), B2 = zero(T)))
            pw_v = merge(pw, (A1 = zero(T), A2 = T(0.5), B1 = one(T), B2 = zero(T)))
            U_wp = (t, x, pr) -> wp.solutions(t, x, pw_u)
            V_wp = (t, x, pr) -> wp.solutions(t, x, pw_v)

            # 2. Wave Dirichlet
            wd = Wave.multisymplectic_problem(;
                T = T, bc = :dirichlet, params = pw,
                xspan = (zero(T), pw.l), xstep = pw.l / 16)
            U_wd = (t, x, pr) -> wd.solutions(t, x, pw_u)
            V_wd = (t, x, pr) -> wd.solutions(t, x, pw_v)

            # 3. SineGordon Dirichlet kink
            sgd = SineGordon.multisymplectic_problem(;
                T = T, bc = :dirichlet, xstep = T(0.125))
            # Exact tangent solutions: spatial shift ∂/∂x and velocity variation ∂/∂v
            U_sg = (t, x, pr) -> ForwardDiff.derivative(
                ξ -> _sg_kink_z(t, ξ, pr.c, pr.velocity), x)
            V_sg = (t, x, pr) -> ForwardDiff.derivative(
                vel -> _sg_kink_z(t, x, pr.c, vel), pr.velocity)

            # 4. PeriodicVectorWave coupled nonlinear (D = 2, n = 6)
            pvw = PeriodicVectorWave.multisymplectic_problem(;
                T = T, xstep = 2 * T(π) / 32)
            # Exact tangent solutions: amplitude variation ∂/∂a and spatial translation ∂/∂x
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
                # Callable form
                r_call = local_conservation_residuals(
                    prob, prob.solutions, t_pt, x_pt; U_fn = U_fn, V_fn = V_fn)
                assert_no_upcast(r_call.energy, T)
                assert_no_upcast(r_call.momentum, T)
                assert_no_upcast(r_call.symplectic, T)

                # Independent derivatives for scale and pointwise form
                z = prob.solutions(t_pt, x_pt, pr)
                zt = ForwardDiff.derivative(τ -> prob.solutions(τ, x_pt, pr), t_pt)
                zx = ForwardDiff.derivative(ξ -> prob.solutions(t_pt, ξ, pr), x_pt)
                ztx = ForwardDiff.derivative(
                    τ -> ForwardDiff.derivative(ξ -> prob.solutions(τ, ξ, pr), x_pt), t_pt)
                U = U_fn(t_pt, x_pt, pr)
                Ut = ForwardDiff.derivative(τ -> U_fn(τ, x_pt, pr), t_pt)
                Ux = ForwardDiff.derivative(ξ -> U_fn(t_pt, ξ, pr), x_pt)
                V = V_fn(t_pt, x_pt, pr)
                Vt = ForwardDiff.derivative(τ -> V_fn(τ, x_pt, pr), t_pt)
                Vx = ForwardDiff.derivative(ξ -> V_fn(t_pt, ξ, pr), x_pt)

                r_pt = local_conservation_residuals(
                    prob, z, zt, zx, ztx; U = U, U_t = Ut, U_x = Ux,
                    V = V, V_t = Vt, V_x = Vx)
                assert_no_upcast(r_pt.energy, T)
                assert_no_upcast(r_pt.momentum, T)
                assert_no_upcast(r_pt.symplectic, T)

                # Scale > 0 from flux/density magnitudes
                E_val = multisymplectic_energy_density(prob, z, zx)
                F_val = multisymplectic_energy_flux(prob, z, zt)
                I_val = multisymplectic_momentum_density(prob, z, zx)
                G_val = multisymplectic_momentum_flux(prob, z, zt)
                tf = multisymplectic_two_forms(prob, U, V)
                assert_no_upcast(E_val, T)
                assert_no_upcast(F_val, T)
                assert_no_upcast(I_val, T)
                assert_no_upcast(G_val, T)
                assert_no_upcast(tf.ω, T)
                assert_no_upcast(tf.κ, T)

                scale_e = max(one(T), abs(E_val), abs(F_val),
                    norm(zt, Inf) * norm(zx, Inf))
                scale_m = max(one(T), abs(I_val), abs(G_val),
                    norm(zt, Inf) * norm(zx, Inf))
                scale_s = max(one(T), abs(tf.ω), abs(tf.κ),
                    norm(Ut, Inf) * norm(V, Inf) + norm(U, Inf) * norm(Vt, Inf),
                    norm(Ux, Inf) * norm(V, Inf) + norm(U, Inf) * norm(Vx, Inf))

                @test abs(r_call.energy) ≤ 64 * eps(T) * scale_e
                @test abs(r_call.momentum) ≤ 64 * eps(T) * scale_m
                @test abs(r_call.symplectic) ≤ 64 * eps(T) * scale_s
                @test abs(r_pt.energy) ≤ 64 * eps(T) * scale_e
                @test abs(r_pt.momentum) ≤ 64 * eps(T) * scale_m
                @test abs(r_pt.symplectic) ≤ 64 * eps(T) * scale_s
            end

            # Periodic spatial integral of E equals Lagrangian total energy ∫ (v⋅∂L/∂v - L) dx
            t_int = T(0.37)
            xg = collect(xgrid(pvw))
            dx = step(xgrid(pvw))
            lag_pvw = PeriodicVectorWave.problem(; T = T, xstep = 2 * T(π) / 32)
            E_ms_total = zero(T)
            E_lag_total = zero(T)
            for xi in xg
                z = pvw.solutions(t_int, xi, pvw.params)
                zx = ForwardDiff.derivative(ξ -> pvw.solutions(t_int, ξ, pvw.params), xi)
                E_ms_total += dx * multisymplectic_energy_density(pvw, z, zx)
                u_l = lag_pvw.solutions.u(t_int, xi, lag_pvw.params)
                v_l = lag_pvw.solutions.v(t_int, xi, lag_pvw.params)
                w_l = lag_pvw.solutions.w(t_int, xi, lag_pvw.params)
                E_lag_total += dx * energy_density(
                    lag_pvw.density, u_l, v_l, w_l, lag_pvw.params)
            end
            @test isapprox(E_ms_total, E_lag_total;
                rtol = 64 * eps(T), atol = 64 * eps(T))
        end

        @testset "Wrong-sign negative controls fail by > 1e-1" begin
            # Use Wave periodic and SineGordon kink where ∂_t E, ∂_x F, ∂_t I, ∂_x G, ∂_t ω, ∂_x κ are O(1)
            pw = (c = 0.7, A1 = 0.8, A2 = 0.3, B1 = 0.5, B2 = 0.2, l = 1.7)
            wp = Wave.multisymplectic_problem(;
                bc = :periodic, params = pw, xspan = (0.0, pw.l), xstep = pw.l / 32)
            sgd = SineGordon.multisymplectic_problem(; bc = :dirichlet, xstep = 0.125)

            for (prob, t_pt, x_pt) in ((wp, 0.43, 0.61), (sgd, 0.35, 0.47))
                pr = prob.params
                zx_of = (τ, ξ) -> ForwardDiff.derivative(s -> prob.solutions(τ, s, pr), ξ)
                zt_of = (τ, ξ) -> ForwardDiff.derivative(s -> prob.solutions(s, ξ, pr), τ)

                # Flip sign of F -> ∂_t E - ∂_x F fails by > 1e-1
                dE_dt = ForwardDiff.derivative(
                    τ -> multisymplectic_energy_density(
                        prob, prob.solutions(τ, x_pt, pr), zx_of(τ, x_pt)),
                    t_pt)
                dF_dx = ForwardDiff.derivative(
                    ξ -> multisymplectic_energy_flux(
                        prob, prob.solutions(t_pt, ξ, pr), zt_of(t_pt, ξ)),
                    x_pt)
                @test abs(dE_dt - dF_dx) > 1e-1

                # Flip sign of G -> ∂_t I - ∂_x G fails by > 1e-1
                dI_dt = ForwardDiff.derivative(
                    τ -> multisymplectic_momentum_density(
                        prob, prob.solutions(τ, x_pt, pr), zx_of(τ, x_pt)),
                    t_pt)
                dG_dx = ForwardDiff.derivative(
                    ξ -> multisymplectic_momentum_flux(
                        prob, prob.solutions(t_pt, ξ, pr), zt_of(t_pt, ξ)),
                    x_pt)
                @test abs(dI_dt - dG_dx) > 1e-1
            end

            # Flip sign of κ on Wave periodic (where ∂_t ω ≠ 0)
            pw_u = merge(pw, (A1 = 1.0, A2 = 0.0, B1 = 0.0, B2 = 0.0))
            pw_v = merge(pw, (A1 = 0.0, A2 = 0.5, B1 = 1.0, B2 = 0.0))
            U_wp = (t, x, p) -> wp.solutions(t, x, pw_u)
            V_wp = (t, x, p) -> wp.solutions(t, x, pw_v)
            dω_dt = ForwardDiff.derivative(
                τ -> multisymplectic_two_forms(
                    wp, U_wp(τ, 0.61, wp.params), V_wp(τ, 0.61, wp.params)).ω,
                0.43)
            dκ_dx = ForwardDiff.derivative(
                ξ -> multisymplectic_two_forms(
                    wp, U_wp(0.43, ξ, wp.params), V_wp(0.43, ξ, wp.params)).κ,
                0.61)
            @test abs(dω_dt - dκ_dx) > 1e-1
        end

        @testset "Diagnostics input validation guards" begin
            wp = Wave.multisymplectic_problem(; xstep = 0.125)
            z = [0.1, 0.2, 0.3]
            @test_throws r"^DimensionMismatch:.*U has length" multisymplectic_two_forms(
                wp, [0.1, 0.2], z)
            @test_throws r"^DimensionMismatch:.*z_x has length" multisymplectic_energy_density(
                wp, z, [0.1, 0.2])
            @test_throws r"^DimensionMismatch:.*z has length" multisymplectic_energy_flux(
                wp, [0.1, 0.2], z)
            @test_throws r"^DimensionMismatch:.*z_x has length" multisymplectic_momentum_density(
                wp, z, [0.1])
            @test_throws r"^DimensionMismatch:.*z has length" multisymplectic_momentum_flux(
                wp, [0.1], z)

            @test_throws r"^ArgumentError:.*Bool" multisymplectic_two_forms(
                wp, [true, false, true], z)
            @test_throws r"^ArgumentError:.*real" multisymplectic_energy_density(
                wp, ComplexF64[1, 2, 3], z)
            @test_throws r"^ArgumentError:.*finite" multisymplectic_energy_flux(
                wp, z, [0.1, NaN, 0.3])
            @test_throws r"^ArgumentError:.*finite" multisymplectic_momentum_density(
                wp, [Inf, 0.2, 0.3], z)
            @test_throws r"^ArgumentError:.*finite" multisymplectic_momentum_flux(
                wp, z, [0.1, -Inf, 0.3])
            @test_throws r"^ArgumentError:.*offset arrays" multisymplectic_energy_density(
                wp, ZeroBasedVector(copy(z)), z)

            # One of U_fn / V_fn missing
            @test_throws r"^ArgumentError:.*both" local_conservation_residuals(
                wp, wp.solutions, 0.2, 0.3; U_fn = wp.solutions)
            @test_throws r"^ArgumentError:.*both" local_conservation_residuals(
                wp, z, z, z, z; U = z, U_t = z, U_x = z)
            @test_throws r"^ArgumentError:.*finite" local_conservation_residuals(
                wp, wp.solutions, NaN, 0.3)
            @test_throws r"^ArgumentError:.*Bool" local_conservation_residuals(
                wp, wp.solutions, true, 0.3)

            # Half-bilinear forms avoid premature overflow when ½ zᵀ M v is finite
            wp64 = Wave.multisymplectic_problem(; bc = :periodic, xstep = 0.125)
            wp32 = Wave.multisymplectic_problem(; T = Float32, bc = :periodic, xstep = 0.125f0)
            F64_hi = multisymplectic_energy_flux(
                wp64, [1.5e154, 0.0, 0.0], [0.0, 0.0, 1.5e154])
            I64_hi = multisymplectic_momentum_density(
                wp64, [1.5e154, 0.0, 0.0], [0.0, 1.5e154, 0.0])
            E64_hi = multisymplectic_energy_density(
                wp64, [1.5e154, 0.0, 0.0], [0.0, 0.0, 1.5e154])
            G64_hi = multisymplectic_momentum_flux(
                wp64, [1.5e154, 0.0, 0.0], [0.0, 1.5e154, 0.0])
            @test isfinite(F64_hi) && isapprox(F64_hi, -1.125e308; rtol = 8 * eps(Float64))
            @test isfinite(I64_hi) && isapprox(I64_hi, -1.125e308; rtol = 8 * eps(Float64))
            @test isfinite(E64_hi) && isapprox(E64_hi, 1.125e308; rtol = 8 * eps(Float64))
            @test isfinite(G64_hi) && isapprox(G64_hi, 1.125e308; rtol = 8 * eps(Float64))
            F32_hi = multisymplectic_energy_flux(
                wp32, Float32[2.0f19, 0.0f0, 0.0f0], Float32[0.0f0, 0.0f0, 2.0f19])
            I32_hi = multisymplectic_momentum_density(
                wp32, Float32[2.0f19, 0.0f0, 0.0f0], Float32[0.0f0, 2.0f19, 0.0f0])
            E32_hi = multisymplectic_energy_density(
                wp32, Float32[2.0f19, 0.0f0, 0.0f0], Float32[0.0f0, 0.0f0, 2.0f19])
            G32_hi = multisymplectic_momentum_flux(
                wp32, Float32[2.0f19, 0.0f0, 0.0f0], Float32[0.0f0, 2.0f19, 0.0f0])
            @test isfinite(F32_hi) && isapprox(F32_hi, -2.0f38; rtol = 8 * eps(Float32))
            @test isfinite(I32_hi) && isapprox(I32_hi, -2.0f38; rtol = 8 * eps(Float32))
            @test isfinite(E32_hi) && isapprox(E32_hi, 2.0f38; rtol = 8 * eps(Float32))
            @test isfinite(G32_hi) && isapprox(G32_hi, 2.0f38; rtol = 8 * eps(Float32))

            # Non-unit custom structure matrices with huge entries rescale (u, M, v) without overflow
            u_b, p_b, π_b = Symbolics.variable(:u), Symbolics.variable(:p),
            Symbolics.variable(:π)
            H_b = MultisymplecticHamiltonian(Symbolics.Num(0), [u_b, p_b, π_b])
            prob_big64 = MultisymplecticPDEProblem(
                1e200 .* [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0],
                1e200 .* [0.0 0.0 -1.0; 0.0 0.0 0.0; 1.0 0.0 0.0],
                H_b; D = 1, bc = :periodic,
                ics_function = (xg, pr) -> zeros(Float64, length(xg), 3),
                timespan = (0.0, 1.0), timestep = 0.25, xspan = (0.0, 1.0), xstep = 0.25)
            F_big64 = multisymplectic_energy_flux(
                prob_big64, [1e200, 0.0, 0.0], [0.0, 0.0, 1e-100])
            I_big64 = multisymplectic_momentum_density(
                prob_big64, [1e200, 0.0, 0.0], [0.0, 1e-100, 0.0])
            @test isfinite(F_big64) && isapprox(F_big64, -0.5e300; rtol = 8 * eps(Float64))
            @test isfinite(I_big64) && isapprox(I_big64, -0.5e300; rtol = 8 * eps(Float64))
            prob_big32 = MultisymplecticPDEProblem(
                1.0f25 .* Float32[0 -1 0; 1 0 0; 0 0 0],
                1.0f25 .* Float32[0 0 -1; 0 0 0; 1 0 0],
                H_b; D = 1, bc = :periodic,
                ics_function = (xg, pr) -> zeros(Float32, length(xg), 3),
                timespan = (0.0f0, 1.0f0), timestep = 0.25f0,
                xspan = (0.0f0, 1.0f0), xstep = 0.25f0)
            F_big32 = multisymplectic_energy_flux(
                prob_big32, Float32[1.0f25, 0.0f0, 0.0f0], Float32[0.0f0, 0.0f0, 1.0f-15])
            @test isfinite(F_big32) && isapprox(F_big32, -0.5f35; rtol = 8 * eps(Float32))
            # Disparate-exponent vectors (e.g. 2^600 paired with 2^-600) must not underflow small entries
            a64_d, b64_d = ldexp(1.0, 600), ldexp(1.0, -600)
            @test multisymplectic_momentum_density(
                wp64, [a64_d, b64_d, 0.0], [a64_d, 0.0, 0.0]) === 0.5
            @test multisymplectic_energy_flux(
                wp64, [a64_d, 0.0, b64_d], [a64_d, 0.0, 0.0]) === 0.5
            @test isapprox(
                multisymplectic_energy_density(wp64, [a64_d, 0.0, b64_d], [
                    a64_d, 0.0, 0.0]),
                -0.5; rtol = 8 * eps(Float64))
            @test isapprox(
                multisymplectic_momentum_flux(wp64, [a64_d, b64_d, 0.0], [a64_d, 0.0, 0.0]),
                -0.5; rtol = 8 * eps(Float64))
            a32_d, b32_d = ldexp(1.0f0, 100), ldexp(1.0f0, -100)
            @test multisymplectic_momentum_density(
                wp32, Float32[a32_d, b32_d, 0.0f0], Float32[a32_d, 0.0f0, 0.0f0]) === 0.5f0
            @test multisymplectic_energy_flux(
                wp32, Float32[a32_d, 0.0f0, b32_d], Float32[a32_d, 0.0f0, 0.0f0]) === 0.5f0
            # Subnormal paired with large entry
            @test isapprox(
                multisymplectic_momentum_density(
                    wp64, [ldexp(1.0, 1023), nextfloat(0.0), 0.0],
                    [ldexp(1.0, 1023), 0.0, 0.0]),
                ldexp(1.0, -52); rtol = 8 * eps(Float64))
            # Zero-primal Dual with nonzero partial must preserve derivative through rescaling
            d_zero_flux = ForwardDiff.derivative(
                s -> multisymplectic_energy_flux(wp64, [s, 0.0, 0.0], [0.0, 0.0, 2.0]), 0.0)
            @test isapprox(d_zero_flux, -1.0; rtol = 8 * eps(Float64))
            # Zero-allocation warm check on rescaled half-bilinear diagnostics
            if Base.JLOptions().check_bounds != 1
                z64 = [0.3, -0.5, 0.7]
                dz64 = [0.2, 0.4, -0.6]
                @test min_allocated(multisymplectic_energy_flux, wp64, z64, dz64) == 0
                @test min_allocated(multisymplectic_momentum_density, wp64, z64, dz64) == 0
                @test min_allocated(multisymplectic_energy_density, wp64, z64, dz64) == 0
                @test min_allocated(multisymplectic_momentum_flux, wp64, z64, dz64) == 0
            end

            # Spatially varying :x-dependent Hamiltonian: ∂_t E + ∂_x F = 0, ∂_t I + ∂_x G = ∂S/∂x
            u_s, p_s, π_s, c_s, x_s = Symbolics.variable(:u), Symbolics.variable(:p),
            Symbolics.variable(:π), Symbolics.variable(:c), Symbolics.variable(:x)
            S_x = (p_s^2 - (1 + (3 // 10) * sin(2 * x_s)) * π_s^2 / c_s^2) / 2
            H_x = MultisymplecticHamiltonian(S_x, [u_s, p_s, π_s]; params = (
                c = 0.7, x = 0.0))
            K_s = [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]
            L_s = [0.0 0.0 -1.0; 0.0 0.0 0.0; 1.0 0.0 0.0]
            for T in (Float64, Float32)
                cval = T(0.7)
                π0 = T(0.6)
                prob_x = MultisymplecticPDEProblem(T.(K_s), T.(L_s), H_x;
                    D = 1,
                    bc = :periodic,
                    ics_function = (xg, pr) -> zeros(T, length(xg), 3),
                    timespan = (zero(T), one(T)),
                    timestep = T(0.25),
                    xspan = (zero(T), one(T)),
                    xstep = T(0.125),
                    params = (c = cval, x = zero(T)))
                # Stationary exact solution: u'(x) = -(1 + 0.3 sin(2x)) π0 / c^2, p = 0, π = π0
                z_stat = (t, x, pr) -> [-(π0 / pr.c^2) * (x - T(3) / T(20) * cos(2 * x)),
                    zero(x), oftype(x, π0)]
                xpt = T(0.43)
                res_x = local_conservation_residuals(prob_x, z_stat, T(0.2), xpt)
                assert_no_upcast(res_x.energy, T)
                assert_no_upcast(res_x.momentum, T)
                dS_dx = -(T(3) / T(10)) * cos(2 * xpt) * π0^2 / cval^2
                @test abs(res_x.energy) ≤ 16 * eps(T)
                @test isapprox(res_x.momentum, dS_dx; rtol = 16 * eps(T), atol = 16 *
                                                                                 eps(T))
            end
        end
    end
end
