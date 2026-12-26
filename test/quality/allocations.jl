# Cross-family size-scaling allocation checks for hot residual, field-solve, Lagrangian, and
# stepping kernels across `Float64` and `Float32`. Each kernel is measured warm through a concrete
# function barrier at two problem sizes whose `O(N)` `Float32` vector allocation difference exceeds
# `ALLOC_DIFF_TOL` (64 bytes, 4× the 16-byte Windows allocation quantisation quantum). Assertions
# are skipped where a run forces `--check-bounds=yes`.

using GeometricBase: parameters, timestep
using GeometricEquations: problem as gproblem
using GeometricIntegratorsBase: GeometricIntegrator, cache, nlsolution, residual!
using MultisymplecticIntegrators
using MultisymplecticIntegrators: vftt_model
using SimpleSplines: Dirichlet, Free, degree, nbasis
using Test

const M = MultisymplecticIntegrators
const ALLOC_DIFF_TOL = 64
const ALLOC_TYPES = (Float64, Float32)

include("../helpers/allocations.jl")

mutable struct _CountingAllocator
    calls::Int
    kw_hits::Int
    sink::Vector{Float64}
end
_CountingAllocator() = _CountingAllocator(0, 0, Float64[])

function _alloc_on_set(state::_CountingAllocator, alloc_calls::NTuple{K, Int}) where {K}
    state.calls += 1
    if state.calls in alloc_calls
        state.sink = Vector{Float64}(undef, 64)
    end
    return length(state.sink)
end

function _kw_alloc(state::_CountingAllocator; n::Int = 0, alloc::Bool = false)
    state.calls += 1
    if n == 64
        state.kw_hits += 1
    end
    if alloc
        state.sink = Vector{Float64}(undef, n)
    end
    return length(state.sink)
end

function _alloc_vec(::Type{T}, n::Int) where {T}
    return zeros(T, n)
end

function _call_residual!(b, x, sol, params, int)
    return residual!(b, x, sol, params, int)
end

function _call_low1d_deposit!(phi, rho, b_vals, xbasis, poisson, X, w)
    return M._low_deposit_and_poisson!(
        phi, rho, b_vals, xbasis, poisson, X, w; compute_residual = false)
end

function _call_low2d_deposit!(Phi, R, bx, by, xbasis, ybasis, poisson, X, Y, w)
    return M._low2d_deposit_and_poisson!(
        Phi, R, bx, by, xbasis, ybasis, poisson, X, Y, w; compute_residual = false)
end

function _call_low3d_deposit!(
        Phi, R, bx, by, bz, xbasis, ybasis, zbasis, poisson, X, Y, Z, w)
    return M._low3d_deposit_and_poisson!(
        Phi, R, bx, by, bz, xbasis, ybasis, zbasis, poisson, X, Y, Z, w;
        compute_residual = false)
end

function _residual_alloc(problem, method, ::Type{T}) where {T}
    int = GeometricIntegrator(problem, method)
    x = copy(nlsolution(cache(int)))
    b = similar(x)
    args = (b, x, nothing, parameters(gproblem(int)), int)
    bytes = min_allocated(_call_residual!, args...)
    @test eltype(b) === T
    return bytes
end

function _low1d_alloc(::Type{T}, nparticles) where {T}
    problem = NonlinearVlasovPoisson.landau_damping(;
        T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
    ansatz = LowFlowMapAnsatz(; degree = 2, ncells = 8, xspan = xspan(problem),
        vspan = vspan(problem), nparticles = nparticles)
    poisson = M._build_low1d_poisson(ansatz)
    X, _, w = M._seed_low_particles(problem, ansatz)
    nx = nbasis(ansatz.xbasis)
    phi = zeros(T, nx)
    rho = zeros(T, nx)
    b_vals = zeros(T, degree(ansatz.xbasis) + 1)
    bytes = min_allocated(_call_low1d_deposit!,
        phi, rho, b_vals, ansatz.xbasis, poisson, X, w)
    @test eltype(phi) === T
    return bytes
end

function _low2d_alloc(::Type{T}, nparticles) where {T}
    problem = NonlinearVlasovPoisson.landau_damping_2d(;
        T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
    ansatz = LowFlowMap2DAnsatz(; degree = (2, 2), ncells = (6, 6), xspan = xspan(problem),
        vspan = vspan(problem), nparticles = nparticles)
    poisson = M._build_low2d_poisson(ansatz)
    X, Y, _, _, w = M._seed_low_2d_particles(problem, ansatz)
    nx, ny = nbasis(ansatz.xbasis), nbasis(ansatz.ybasis)
    Phi = zeros(T, nx, ny)
    R = zeros(T, nx, ny)
    bx = zeros(T, degree(ansatz.xbasis) + 1)
    by = zeros(T, degree(ansatz.ybasis) + 1)
    bytes = min_allocated(_call_low2d_deposit!,
        Phi, R, bx, by, ansatz.xbasis, ansatz.ybasis, poisson, X, Y, w)
    @test eltype(Phi) === T
    return bytes
end

function _low3d_alloc(::Type{T}, nparticles) where {T}
    problem = NonlinearVlasovPoisson.landau_damping_3d(;
        T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
    ansatz = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (4, 4, 4),
        xspan = xspan(problem), vspan = vspan(problem), nparticles = nparticles)
    poisson = M._build_low3d_poisson(ansatz)
    X, Y, Z, _, _, _, w = M._seed_low_3d_particles(problem, ansatz)
    nx, ny, nz = nbasis(ansatz.xbasis), nbasis(ansatz.ybasis), nbasis(ansatz.zbasis)
    Phi = zeros(T, nx, ny, nz)
    R = zeros(T, nx, ny, nz)
    bx = zeros(T, degree(ansatz.xbasis) + 1)
    by = zeros(T, degree(ansatz.ybasis) + 1)
    bz = zeros(T, degree(ansatz.zbasis) + 1)
    bytes = min_allocated(_call_low3d_deposit!,
        Phi, R, bx, by, bz, ansatz.xbasis, ansatz.ybasis,
        ansatz.zbasis, poisson, X, Y, Z, w)
    @test eltype(Phi) === T
    return bytes
end

function _vm_alloc(::Type{T}, nx::Int, nv::Int) where {T}
    problem = VlasovMaxwell1D2VProblem(; timespan = (zero(T), T(0.2)), timestep = T(0.1))
    state = M._vm_setup(problem, VlasovMaxwellSplitting(; nmodes = 2, nx = nx, nv = nv))
    bytes = min_allocated(M._vm_step!, state, timestep(problem))
    @test eltype(state.x) === T
    return bytes
end

function _vftt_alloc(::Type{T}, nq::Int) where {T}
    problem = SeparableLagrangianPDEProblem(;
        xspan = ((zero(T), one(T)), (zero(T), one(T))),
        timespan = (zero(T), T(0.03)), timestep = T(0.015),
        c = T(0.5), m = T(0.5), β = T(1.0))
    q = T[0.7, 0.3, 0.4, 0.25, 0.25]
    qdot = T[0.0, 0.2, -0.1, 0.0, 0.0]
    ansatz = VariationalFTTAnsatz(q, qdot; nq = nq, inertia = T(1e-4))
    model = vftt_model(problem, ansatz)
    scratch = M._VFTTScratch{T}(nq, 1, 2)
    L, E = M._vftt_lagrangian(model, q, qdot, scratch)
    @test typeof(L) === T && typeof(E) === T
    return min_allocated(M._vftt_lagrangian, model, q, qdot, scratch)
end

function _kvh_alloc(::Type{T}, Nx::Int, Nv::Int) where {T}
    problem = NonlinearVlasovPoisson.landau_damping(;
        T = T, alpha = T(0.05), k = T(0.5),
        timespan = (zero(T), T(0.1)), timestep = T(0.05))
    ansatz = RationalChebyshevKvHAnsatz(; Nx = Nx, Nv = Nv, Lv = T(2.5), Vc = T(7))
    basis = M.kvh_basis(problem, ansatz)
    z = M.kvh_initial_state(basis, problem)
    g = similar(z)
    r = similar(z)
    step_params = M._kvh_step_params(basis, z, zero(T))
    work = M._KvHWorkspace{T}(Nx, Nv)
    b_grad = min_allocated(M.kvh_gradient!, g, basis, z, step_params.E, work)
    b_res = min_allocated(M._kvh_residual!, r, z, step_params)
    @test eltype(g) === T && eltype(r) === T
    return b_grad, b_res
end

@testset "min_allocated helper" begin
    s_zero = _CountingAllocator()
    @test_throws r"^ArgumentError: min_allocated requires n >= 1, got 0$" min_allocated(
        0, _alloc_on_set, s_zero, (1,))
    @test s_zero.calls == 0

    s_neg = _CountingAllocator()
    @test_throws r"^ArgumentError: min_allocated requires n >= 1, got -3$" min_allocated(
        -3, _alloc_on_set, s_neg, (1,))
    @test s_neg.calls == 0

    # skipped where a run forces `--check-bounds=yes`
    if Base.JLOptions().check_bounds != 1
        @test min_allocated(collect, Float64[1.0, 2.0, 3.0, 4.0]) > 0

        # Warm-up exclusion (both directions):
        # 1) Allocation on call 1 only (warm-up) is excluded from measured calls 2..6.
        s_warm = _CountingAllocator()
        @test min_allocated(_alloc_on_set, s_warm, (1,)) == 0
        @test s_warm.calls == 6

        # 2) Non-allocating warm-up on call 1 does not hide allocations on all measured calls 2..6.
        s_meas = _CountingAllocator()
        @test min_allocated(_alloc_on_set, s_meas, (2, 3, 4, 5, 6)) > 0
        @test s_meas.calls == 6

        # Spike filtering on first, middle, and final measured calls (calls 2, 4, 6).
        for spike_call in (2, 4, 6)
            s_spike = _CountingAllocator()
            @test min_allocated(_alloc_on_set, s_spike, (spike_call,)) == 0
            @test s_spike.calls == 6
        end

        # Final reading n + 1 as sole zero-allocation call (default n = 5 and explicit n = 3).
        s_last5 = _CountingAllocator()
        @test min_allocated(_alloc_on_set, s_last5, (1, 2, 3, 4, 5)) == 0
        @test s_last5.calls == 6

        s_last3 = _CountingAllocator()
        @test min_allocated(3, _alloc_on_set, s_last3, (1, 2, 3)) == 0
        @test s_last3.calls == 4

        # Explicit n = 1: warm-up excluded and single measured call observed.
        s_one_zero = _CountingAllocator()
        @test min_allocated(1, _alloc_on_set, s_one_zero, (1,)) == 0
        @test s_one_zero.calls == 2

        s_one_alloc = _CountingAllocator()
        @test min_allocated(1, _alloc_on_set, s_one_alloc, (2,)) > 0
        @test s_one_alloc.calls == 2

        # Keyword forwarding (including a keyword named `n` and an allocating kwarg),
        # verified on both default and explicit-n overloads and across warm-up + measured calls.
        s_kw_alloc = _CountingAllocator()
        @test min_allocated(_kw_alloc, s_kw_alloc; n = 64, alloc = true) > 0
        @test s_kw_alloc.calls == 6
        @test s_kw_alloc.kw_hits == 6
        @test length(s_kw_alloc.sink) == 64

        s_kw_zero = _CountingAllocator()
        @test min_allocated(_kw_alloc, s_kw_zero; n = 64, alloc = false) == 0
        @test s_kw_zero.calls == 6
        @test s_kw_zero.kw_hits == 6

        s_kw_n3 = _CountingAllocator()
        @test min_allocated(3, _kw_alloc, s_kw_n3; n = 64, alloc = true) > 0
        @test s_kw_n3.calls == 4
        @test s_kw_n3.kw_hits == 4
        @test length(s_kw_n3.sink) == 64
    end
end

@testset "Size-scaling allocations" begin
    # skipped where a run forces `--check-bounds=yes`
    if Base.JLOptions().check_bounds != 1
        @testset "Positive and synthetic O(N) controls" begin
            v = Float64[1.0, 2.0, 3.0, 4.0]
            @test min_allocated(collect, v) > 0
            @testset "Synthetic O(N) allocator, T = $T" for T in ALLOC_TYPES
                b_small = min_allocated(() -> _alloc_vec(T, 8))
                b_large = min_allocated(() -> _alloc_vec(T, 32))
                @test abs(b_large - b_small) > ALLOC_DIFF_TOL
            end
        end

        @testset "T = $T" for T in ALLOC_TYPES
            wave_prob = Wave.problem(;
                T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1), xstep = T(0.05))
            sg_prob = SineGordon.problem(;
                T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1), xstep = T(0.05))

            @testset "TensorBSplineAnsatz: $cname" for (cname, c, xb) in (
                ("CoefficientRestriction", CoefficientRestriction(), Dirichlet()),
                ("WeakInitialCondition", WeakInitialCondition(), Dirichlet()),
                ("WeakInitialAndBoundaryConditions",
                WeakInitialAndBoundaryConditions(), Free()),
                ("HardConstraintLifting", HardConstraintLifting(), Dirichlet())
            )
                m_small = SpaceTimeGalerkin(
                    TensorBSplineAnsatz(; degree = 2, ncells = (2, 8),
                        xspan = (zero(T), one(T)), x_boundary = xb), c)
                m_large = SpaceTimeGalerkin(
                    TensorBSplineAnsatz(; degree = 2, ncells = (2, 32),
                        xspan = (zero(T), one(T)), x_boundary = xb), c)
                b_small = _residual_alloc(wave_prob, m_small, T)
                b_large = _residual_alloc(wave_prob, m_large, T)
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "CoMovingSplineAnsatz" begin
                m_small = SpaceTimeGalerkin(
                    CoMovingSplineAnsatz(; degree = 2, ncells = (2, 8),
                        xspan = (zero(T), one(T))), CoefficientRestriction())
                m_large = SpaceTimeGalerkin(
                    CoMovingSplineAnsatz(; degree = 2, ncells = (2, 32),
                        xspan = (zero(T), one(T))), CoefficientRestriction())
                b_small = _residual_alloc(sg_prob, m_small, T)
                b_large = _residual_alloc(sg_prob, m_large, T)
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "CellAnsatz" begin
                periodic_prob = SineGordon.periodic_problem(; T = T,
                    timespan = (zero(T), T(0.02)), timestep = T(0.01), xstep = T(0.05))
                cells(ncells) = SpaceTimeGalerkin(
                    CellAnsatz(; degree = 3, ncells = ncells, xspan = (zero(T), one(T)),
                        features = CharacteristicPair(tanh, 2)), FaceMultipliers(2, 2))
                b_small = _residual_alloc(periodic_prob, cells(4), T)
                b_large = _residual_alloc(periodic_prob, cells(16), T)
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "SpatialELMAnsatz" begin
                m_small = SpaceTimeGalerkin(
                    SpatialELMAnsatz(; xspan = (zero(T), one(T)),
                        nfeatures = 8, features = :tanh), CoefficientRestriction())
                m_large = SpaceTimeGalerkin(
                    SpatialELMAnsatz(; xspan = (zero(T), one(T)),
                        nfeatures = 32, features = :tanh), CoefficientRestriction())
                b_small = _residual_alloc(wave_prob, m_small, T)
                b_large = _residual_alloc(wave_prob, m_large, T)
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "FixedBoundaryNetwork" begin
                m_small = SpaceTimeGalerkin(
                    FixedBoundaryNetwork(;
                        nfeatures = 4, St = 2, xspan = (zero(T), one(T)),
                        ncells = 8, D = 1), FixedBoundary())
                m_large = SpaceTimeGalerkin(
                    FixedBoundaryNetwork(;
                        nfeatures = 16, St = 6, xspan = (zero(T), one(T)),
                        ncells = 32, D = 1), FixedBoundary())
                b_small = _residual_alloc(wave_prob, m_small, T)
                b_large = _residual_alloc(wave_prob, m_large, T)
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "BoxScheme" begin
                sg_small = SineGordon.problem(; T = T, timespan = (zero(T), T(0.2)),
                    timestep = T(0.1), xstep = one(T) / 16)
                sg_large = SineGordon.problem(; T = T, timespan = (zero(T), T(0.2)),
                    timestep = T(0.1), xstep = one(T) / 64)
                b_small = _residual_alloc(sg_small, BoxScheme(), T)
                b_large = _residual_alloc(sg_large, BoxScheme(), T)
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "LowVariationalCoupling 1D" begin
                b_small = _low1d_alloc(T, (8, 8))
                b_large = _low1d_alloc(T, (16, 16))
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "LowVariationalCoupling 2D" begin
                b_small = _low2d_alloc(T, (2, 2, 2, 2))
                b_large = _low2d_alloc(T, (4, 4, 2, 2))
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "LowVariationalCoupling 3D" begin
                b_small = _low3d_alloc(T, (2, 2, 2, 4))
                b_large = _low3d_alloc(T, (4, 4, 2, 4))
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "VlasovMaxwellSplitting" begin
                b_small = _vm_alloc(T, 4, 4)
                b_large = _vm_alloc(T, 8, 8)
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "VariationalFTTAnsatz" begin
                b_small = _vftt_alloc(T, 8)
                b_large = _vftt_alloc(T, 32)
                @test abs(b_large - b_small) <= ALLOC_DIFF_TOL
                @test b_large <= ALLOC_DIFF_TOL
            end

            @testset "RationalChebyshevKvHAnsatz" begin
                b_grad_s, b_res_s = _kvh_alloc(T, 4, 8)
                b_grad_l, b_res_l = _kvh_alloc(T, 8, 16)
                @test abs(b_grad_l - b_grad_s) <= ALLOC_DIFF_TOL
                @test b_grad_l <= ALLOC_DIFF_TOL
                @test abs(b_res_l - b_res_s) <= ALLOC_DIFF_TOL
                @test b_res_l <= ALLOC_DIFF_TOL
            end
        end
    end
end
