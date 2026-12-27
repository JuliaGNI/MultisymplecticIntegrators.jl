# The entry points of the inference and JET checks: ten `GeometricIntegrator` methods in
# `QUALITY_METHODS` — six pairs of an ansatz and a coupling that the slab integrator accepts, the
# box scheme, the method of lines of a nested symbolic chain with the derivatives of ForwardDiff and
# with those of SymbolicNeuralNetworks, and the tangent bubble method of the same chain — each
# built at `T ∈ (Float64, Float32)` and `D ∈ (1, 2)`, unforced and forced; `quality_comoving_entry`
# for `CoMovingSplineAnsatz` with `CoefficientRestriction` on `SineGordon.problem`;
# `quality_cells_entry` for `CellAnsatz` with `FaceMultipliers` on `SineGordon.periodic_problem`,
# unforced and forced; and `QUALITY_SPECIALIZED_CASES` for specialized integrator families
# (`LowVariationalCoupling` 1D/2D/3D, `FibredSchurCoupling`, `VlasovMaxwellSplitting`,
# `VariationalFTTAnsatz`, `RationalChebyshevKvHAnsatz`, first-order `BoxScheme` / `EulerBoxScheme` and
# arbitrary-order `GaussLegendreMRK` / `LobattoIIIAIIIBMRK` on `MultisymplecticPDEProblem`, and
# `LeafMethod` on `ScalarLawProblem`) at `T ∈ (Float64, Float32)`. The unforced problem is
# `Wave.problem` for `D = 1` and `VectorWave.problem` for `D = 2`; the forced one is the
# manufactured problem of `manufactured.jl`, whose forcing returns a real number at `D = 1` and one
# value per component at `D = 2`, the two forms a forcing may take. Every method is built at a small
# size, because the checks read types, not values.

using AbstractNeuralNetworks: Linear, NestedSymbolicChain, PolynomialLayer
using MultisymplecticIntegrators
using MultisymplecticIntegrators: vftt_lagrangian, vftt_mass_matrix, vftt_model,
                                  vftt_step!, vftt_stepper
using SimpleSplines: Dirichlet, Free
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, history,
                                integrate_step!, nlsolution, residual!, solutionstep
using GeometricBase: parameters, timestep
using GeometricEquations: problem as gproblem
using GeometricSolutions: GeometricSolution

include("manufactured.jl")
include("leaf_families.jl")

const QUALITY_TYPES = (Float64, Float32)
const QUALITY_COMPONENTS = (1, 2)
const QUALITY_FORCED = (false, true)

function quality_problem(T, D)
    kwargs = (T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1), xstep = T(0.05))
    D == 1 && return Wave.problem(; kwargs...)
    return VectorWave.problem(; kwargs...)
end

function quality_spline(T, x_boundary)
    TensorBSplineAnsatz(degree = 2, ncells = (2, 10), xspan = (zero(T), one(T)),
        x_boundary = x_boundary)
end

function quality_fixed_boundary(T, D)
    FixedBoundaryNetwork(
        nfeatures = 4, St = 2, xspan = (zero(T), one(T)), ncells = 8, D = D)
end

# Each method by name, as a function of `T` and `D` that builds it.
const QUALITY_METHODS = [
    "B-spline ansatz, coefficient restriction" =>
        (T, D) -> SpaceTimeGalerkin(
            quality_spline(T, Dirichlet()), CoefficientRestriction()),
    "B-spline ansatz, weak initial condition" =>
        (T, D) -> SpaceTimeGalerkin(
            quality_spline(T, Dirichlet()), WeakInitialCondition()),
    "B-spline ansatz, weak initial and boundary conditions" =>
        (T, D) -> SpaceTimeGalerkin(
            quality_spline(T, Free()), WeakInitialAndBoundaryConditions()),
    "B-spline ansatz, hard constraint lifting" =>
        (T, D) -> SpaceTimeGalerkin(
            quality_spline(T, Dirichlet()), HardConstraintLifting()),
    "fixed-boundary network, fixed boundary" =>
        (T, D) -> SpaceTimeGalerkin(
            quality_fixed_boundary(T, D), FixedBoundary()),
    "spatial ELM ansatz, coefficient restriction" =>
        (T, D) -> SpaceTimeGalerkin(
            SpatialELMAnsatz(xspan = (zero(T), one(T)), nfeatures = 8, features = :tanh),
            CoefficientRestriction()),
    "box scheme" => (T, D) -> BoxScheme(),
    "method of lines" =>
        (T, D) -> MethodOfLines(
            NestedSymbolicAnsatz(NestedSymbolicChain(PolynomialLayer(1, 2), Linear(2, D));
                x_boundary = Free(), ncells = 4),
            fill(T(0.1), 2D)),
    "method of lines (symbolic)" =>
        (T, D) -> MethodOfLines(
            NestedSymbolicAnsatz(NestedSymbolicChain(PolynomialLayer(1, 2), Linear(2, D));
                x_boundary = Free(), ncells = 4, derivatives = :symbolic),
            fill(T(0.1), 2D)),
    "tangent bubble" =>
        (T, D) -> TangentBubbleMethod(
            NestedSymbolicAnsatz(NestedSymbolicChain(PolynomialLayer(1, 2), Linear(2, D));
                x_boundary = Free(), ncells = 4),
            fill(T(0.1), 2D))
]

"""
    quality_forced_problem(T, D)

The manufactured problem with `D` components in the element type `T`, on the spans and steps of
`quality_problem`.
"""
function quality_forced_problem(T, D)
    manufactured_problem(; D = D, timestep = T(0.1), nx = 20, T = T, tend = 0.2)
end

"""
    quality_entry(make, T, D, forced)

The integrator of the method that `make(T, D)` builds on the problem of `T` and `D`, forced or
not, and the arguments `(b, x, sol, params, int)` of its `residual!`: `x` is a copy of the cache's
nonlinear solution and `b` a buffer of its shape. `sol` is `nothing` on the unforced problem, which
does not read it, and the current state of a solution step on the forced one, whose forcing reads
its time.
"""
function quality_entry(make, T, D, forced::Bool)
    problem = forced ? quality_forced_problem(T, D) : quality_problem(T, D)
    int = GeometricIntegrator(problem, make(T, D))
    sol = forced ? current(solutionstep(int, GeometricSolution(problem)[0])) : nothing
    x = copy(nlsolution(cache(int)))
    b = similar(x)
    return int, (b, x, sol, parameters(gproblem(int)), int)
end

"""
    quality_comoving_entry(T)

The integrator of `CoMovingSplineAnsatz` with `CoefficientRestriction()` on `SineGordon.problem` in
element type `T`, and the arguments `(b, x, nothing, params, int)` of its `residual!`.
"""
function quality_comoving_entry(T)
    problem = SineGordon.problem(; T = T, timespan = (zero(T), T(0.2)),
        timestep = T(0.1), xstep = T(0.05))
    ansatz = CoMovingSplineAnsatz(; degree = 2, ncells = (2, 8), xspan = (zero(T), one(T)))
    int = GeometricIntegrator(problem, SpaceTimeGalerkin(ansatz, CoefficientRestriction()))
    x = copy(nlsolution(cache(int)))
    b = similar(x)
    return int, (b, x, nothing, parameters(gproblem(int)), int)
end

"""
    quality_cells_entry(T, forced)

The integrator of a `CellAnsatz` with a `CharacteristicPair` and `FaceMultipliers` on
`SineGordon.periodic_problem` in element type `T`, forced or not, and the arguments
`(b, x, sol, params, int)` of its `residual!`, as [`quality_entry`](@ref) gives them.
"""
function quality_cells_entry(T, forced::Bool)
    base = SineGordon.periodic_problem(; T = T, timespan = (zero(T), T(0.02)),
        timestep = T(0.01), xstep = T(0.05))
    problem = forced ?
              LagrangianPDEProblem(base.density; ics_function = base.ics_function,
        bcs_function = base.bcs_function, timespan = base.timespan,
        timestep = base.timestep, xspan = base.xspan, xstep = base.xstep,
        params = parameters(base), forcing = (t, x, p) -> sin(x) * cos(t)) : base
    ansatz = CellAnsatz(; degree = 3, ncells = 4, xspan = (zero(T), one(T)),
        features = CharacteristicPair(tanh, 2))
    int = GeometricIntegrator(problem, SpaceTimeGalerkin(ansatz, FaceMultipliers(2, 2)))
    sol = forced ? current(solutionstep(int, GeometricSolution(problem)[0])) : nothing
    x = copy(nlsolution(cache(int)))
    b = similar(x)
    return int, (b, x, sol, parameters(gproblem(int)), int)
end

function _quality_low1d_calls(T)
    problem = NonlinearVlasovPoisson.landau_damping(;
        T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
    ansatz = LowFlowMapAnsatz(; degree = 2, ncells = 8, xspan = xspan(problem),
        vspan = vspan(problem), nparticles = (8, 8))
    coupling = LowVariationalCoupling(; scheme = :midpoint)
    return (("_integrate_low", MultisymplecticIntegrators._integrate_low,
        (problem, ansatz, coupling)),)
end

function _quality_low2d_calls(T)
    problem = NonlinearVlasovPoisson.landau_damping_2d(;
        T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
    ansatz = LowFlowMap2DAnsatz(; degree = (2, 2), ncells = (6, 6), xspan = xspan(problem),
        vspan = vspan(problem), nparticles = (2, 2, 2, 2))
    coupling = LowVariationalCoupling(; scheme = :midpoint)
    return (("_integrate_low_2d", MultisymplecticIntegrators._integrate_low_2d,
        (problem, ansatz, coupling)),)
end

function _quality_low3d_calls(T)
    problem = NonlinearVlasovPoisson.landau_damping_3d(;
        T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
    ansatz = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (4, 4, 4),
        xspan = xspan(problem), vspan = vspan(problem), nparticles = (2, 2, 2, 4))
    coupling = LowVariationalCoupling(; scheme = :midpoint)
    return (("_integrate_low_3d", MultisymplecticIntegrators._integrate_low_3d,
        (problem, ansatz, coupling)),)
end

function _quality_fibred_calls(T)
    problem = LinearisedParityVlasov.maxwellian(;
        T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
    ansatz = FibredSpaceTimeAnsatz(; degree = (2, 2), ncells = (6, 6),
        xspan = xspan(problem), vspan = vspan(problem))
    return (("_integrate_fibred", MultisymplecticIntegrators._integrate_fibred,
        (problem, ansatz)),)
end

function _quality_vlasov_maxwell_calls(T)
    problem = VlasovMaxwell1D2VProblem(; timespan = (zero(T), T(0.2)), timestep = T(0.1))
    method = VlasovMaxwellSplitting(; nmodes = 2, nx = 4, nv = 4)
    state = MultisymplecticIntegrators._vm_setup(problem, method)
    return (("integrate", integrate, (problem, method)),
        ("_vm_step!", MultisymplecticIntegrators._vm_step!, (state, timestep(problem))))
end

function _quality_vftt_calls(T)
    problem = SeparableLagrangianPDEProblem(;
        xspan = ((zero(T), one(T)), (zero(T), one(T))),
        timespan = (zero(T), T(0.03)), timestep = T(0.015),
        c = T(0.5), m = T(0.5), β = T(1.0))
    q = T[0.7, 0.3, 0.4, 0.25, 0.25]
    v = T[0.0, 0.2, -0.1, 0.0, 0.0]
    ansatz = VariationalFTTAnsatz(q, v; nq = 8, inertia = T(1e-4))
    model = vftt_model(problem, ansatz)
    stepper = vftt_stepper(model, timestep(problem), length(q))
    p0 = vftt_mass_matrix(problem, ansatz, q) * v
    guess = q .+ timestep(problem) .* v
    return (("vftt_lagrangian", vftt_lagrangian, (problem, ansatz, q, v)),
        ("vftt_mass_matrix", vftt_mass_matrix, (problem, ansatz, q)),
        ("vftt_step!", vftt_step!, (stepper, q, p0, guess)),
        ("integrate", integrate, (problem, ansatz)))
end

function _quality_kvh_calls(T)
    problem = NonlinearVlasovPoisson.landau_damping(;
        T = T, alpha = T(0.05), k = T(0.5),
        timespan = (zero(T), T(0.1)), timestep = T(0.05))
    ansatz = RationalChebyshevKvHAnsatz(; Nx = 4, Nv = 8, Lv = T(2.5), Vc = T(7))
    basis = MultisymplecticIntegrators.kvh_basis(problem, ansatz)
    z = MultisymplecticIntegrators.kvh_initial_state(basis, problem)
    g = similar(z)
    r = similar(z)
    step_params = MultisymplecticIntegrators._kvh_step_params(basis, z, zero(T))
    work = MultisymplecticIntegrators._KvHWorkspace{T}(basis.Nx, basis.Nv)
    return (
        ("kvh_gradient!", MultisymplecticIntegrators.kvh_gradient!,
            (g, basis, z, step_params.E, work)),
        ("_kvh_residual!", MultisymplecticIntegrators._kvh_residual!, (r, z, step_params)),
        ("integrate", integrate, (problem, ansatz)))
end

function _quality_ms_forced_problem(::Type{T}) where {T <: AbstractFloat}
    base = Wave.multisymplectic_problem(; T = T, bc = :periodic,
        timespan = (zero(T), T(0.2)), timestep = T(0.1), xspan = (zero(T), one(T)),
        xstep = one(T) / 8)
    forcing_fn = (t, x, p) -> (sin(2 * T(π) * x) * cos(t), zero(T), zero(T))
    return MultisymplecticPDEProblem(base.K, base.L, hamiltonian(base);
        D = base.D, bc = :periodic, ics_function = base.ics_function,
        timespan = base.timespan, timestep = base.timestep,
        xspan = base.xspan, xstep = base.xstep,
        params = parameters(base), forcing = forcing_fn)
end

function _quality_ms_method_calls(method, ::Type{T}) where {T <: AbstractFloat}
    prob_u = Wave.multisymplectic_problem(; T = T, bc = :periodic,
        timespan = (zero(T), T(0.2)), timestep = T(0.1), xspan = (zero(T), one(T)),
        xstep = one(T) / 8)
    int_u = GeometricIntegrator(prob_u, method)
    x_u = copy(nlsolution(cache(int_u)))
    b_u = similar(x_u)
    ss_u = solutionstep(int_u, GeometricSolution(prob_u)[0])

    prob_f = _quality_ms_forced_problem(T)
    int_f = GeometricIntegrator(prob_f, method)
    x_f = copy(nlsolution(cache(int_f)))
    b_f = similar(x_f)
    ss_f = solutionstep(int_f, GeometricSolution(prob_f)[0])

    return (
        ("residual! (unforced)", residual!,
            (b_u, x_u, nothing, parameters(gproblem(int_u)), int_u)),
        ("integrate_step! (unforced)", integrate_step!,
            (current(ss_u), history(ss_u), parameters(gproblem(int_u)), int_u)),
        ("residual! (forced)", residual!,
            (b_f, x_f, current(ss_f), parameters(gproblem(int_f)), int_f)),
        ("integrate_step! (forced)", integrate_step!,
            (current(ss_f), history(ss_f), parameters(gproblem(int_f)), int_f)))
end

_quality_ms_box_calls(T) = _quality_ms_method_calls(BoxScheme(), T)
_quality_euler_box_calls(T) = _quality_ms_method_calls(EulerBoxScheme(), T)
_quality_gauss_mrk_calls(T) = _quality_ms_method_calls(GaussLegendreMRK(), T)
_quality_lobatto_mrk_calls(T) = _quality_ms_method_calls(LobattoIIIAIIIBMRK(), T)

function _quality_leaf_calls(T)
    problem, method = transport_problem(T; tend = 0.2), transport_method(T)
    int = GeometricIntegrator(problem, method)
    x = copy(nlsolution(cache(int)))
    ss = solutionstep(int, GeometricSolution(problem)[0])
    params = parameters(problem)
    checks = (
        MultisymplecticIntegrators.LeafSystem(problem, method), problem, method.parameters)
    return (("residual!", residual!, (similar(x), x, nothing, params, int)),
        ("integrate_step!", integrate_step!, (current(ss), history(ss), params, int)),
        ("check_leaf_start", MultisymplecticIntegrators.check_leaf_start, checks))
end

# Specialized integrator families by name, each mapping `T` to a tuple of `(label, f, args)` calls.
const QUALITY_SPECIALIZED_CASES = [
    "Low variational coupling 1D" => _quality_low1d_calls,
    "Low variational coupling 2D" => _quality_low2d_calls,
    "Low variational coupling 3D" => _quality_low3d_calls,
    "Fibred Schur coupling" => _quality_fibred_calls,
    "Vlasov-Maxwell splitting" => _quality_vlasov_maxwell_calls,
    "Variational FTT ansatz" => _quality_vftt_calls,
    "Rational-Chebyshev KvH ansatz" => _quality_kvh_calls,
    "Multisymplectic box scheme" => _quality_ms_box_calls,
    "Euler box scheme" => _quality_euler_box_calls,
    "Gauss-Legendre MRK" => _quality_gauss_mrk_calls,
    "Lobatto IIIA-IIIB MRK" => _quality_lobatto_mrk_calls,
    "Leaf method" => _quality_leaf_calls
]
