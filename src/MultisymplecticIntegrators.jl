module MultisymplecticIntegrators

using GeometricBase
using GeometricEquations
using GeometricIntegratorsBase
using GeometricSolutions
using LinearAlgebra: Diagonal, I, Symmetric, UpperTriangular, axpy!,
                     bunchkaufman, cholesky, dot, eigen, eigvals, eigvals!, issuccess,
                     ldiv!, lu, lu!, mul!, norm, opnorm, qr, schur, svd!, svdvals, svdvals!
using LinearAlgebra.LAPACK: gbtrf!, gbtrs!
using SimpleSplines
import ForwardDiff
import GeometricSolvers
import DiffRules: diffrule, diffrules
import Base: mightalias
import ForwardDiff: Chunk, Dual, GradientConfig, HessianConfig, JacobianConfig, Tag,
                    gradient!, hessian!, jacobian, jacobian!,
                    partials as dual_partials,
                    value, ≺
using ADTypes: AutoForwardDiff, AutoSparse, KnownJacobianSparsityDetector
using SparseArrays: SparseMatrixCSC, nonzeros, nzrange, rowvals, sparse
using SparseMatrixColorings: GreedyColoringAlgorithm
using Random: Xoshiro
using RungeKutta: TableauGauss, TableauLobattoIIIAIIIB
using SpecialFunctions: erfcinv
import SpecialFunctions: erf
using StaticArrays: SMatrix, SVector
using Symbolics

import SimpleSplines: SplineQuadrature, SpectralOperator, TensorProductBasis,
                      TensorProductQuadrature, BSplineBasis, Mesh, UniformMesh, evaluate,
                      evaluate! as spline_evaluate!, evaluate_all!,
                      basis, bases, basis_index, basis_integrals, basis_values,
                      breakpoints, degree, mesh, nbasis, ncells, quadrature_nodes,
                      quadrature_weights, l2_projection!, nodes as spline_nodes
import AbstractNeuralNetworks: Chain, NeuralNetwork, input_dimension, output_dimension,
                               parameter_partition, params
import AbstractNeuralNetworks: MishActivation, RationalActivation, SiLUActivation,
                               SinActivation, SnakeActivation, SwishActivation
import NeuralNetworkParameters: flatten, unflatten
import SymbolicNeuralNetworks: SymbolicNeuralNetwork, Jacobian, derivative,
                               build_nn_function, flat_parameter_gradient
import GeometricBase: datatype, timetype, arrtype, equtype, timespan, timestep, parameters,
                      periodicity, ntime, initialstate, integrate, update!, nodes
import GeometricEquations: initial_conditions, GeometricProblem, GeometricEquation,
                           compute_vectorfields!, problem, equation
import GeometricIntegratorsBase: GeometricIntegrator, reset!, cache, default_extrapolation,
                                 NoExtrapolation
import GeometricIntegratorsBase: Cache, CacheType, IntegratorCache,
                                 nlsolution, default_solver, default_options,
                                 initial_guess!, method, init, solve!, solve_step!,
                                 withoutsolver,
                                 integrate_step!, residual!, solver, initsolver,
                                 copy_internal_variables!, internal
import GeometricSolutions: ntimesteps

# abstract types
include("methods.jl")
export SpaceTimeAnsatz, SpaceTimeMethod, SlabCoupling, SlabInitialGuess, SlabTarget,
       SlabFitMethod

# problems
include("problems/lagrangian_density.jl")
export LagrangianDensity, derivative_u, derivative_v, derivative_w, derivatives,
       point_parameters

include("problems/lagrangian_problem.jl")
export LagrangianEquation, LagrangianPDEProblem, xspan, xstep, xgrid, components,
       field_initial_data, field_side_data, field_exact, convert_parameters

include("problems/multisymplectic_problem.jl")
export MultisymplecticEquation, MultisymplecticHamiltonian,
       gradient_S, gradient_S!, is_linear_hamiltonian,
       MultisymplecticPDEProblem, state_dim, spatial_bc, is_periodic,
       structure_matrices, hamiltonian, image_basis,
       covariant_legendre_transform, multisymplectic_problem

include("problems/scalar_law.jl")
export ScalarLawEquation, ScalarLawProblem

include("problems/wave.jl")
export Wave, VectorWave

include("problems/sine_gordon.jl")
export SineGordon

include("problems/periodic_vector_wave.jl")
export PeriodicVectorWave

include("problems/linear_layer.jl")
export LinearLayer

include("problems/linear_transport.jl")
export LinearTransport

include("problems/fibred_problem.jl")
export FibredLagrangianProblem, LinearisedParityVlasov, vspan

include("problems/low_vlasov_problem.jl")
export LowVlasovProblem, LowVlasov2DProblem, LowVlasov3DProblem, NonlinearVlasovPoisson

include("problems/vlasov_maxwell_1d2v.jl")
export VlasovMaxwell1D2VProblem

include("problems/separable_problem.jl")
export SeparableLagrangianPDEProblem

# the weak form of a slab on its tensor quadrature
include("core/weak_form.jl")

# the ansatz
include("ansatz/tensor_bspline.jl")
export TensorBSplineAnsatz, degree, ncells, quadrature,
       is_linear_in_coefficients,
       space_quadrature_nodes

# the round-off bound of a step's residual
include("core/roundoff.jl")

# the slab core
include("core/slab_integrator.jl")
export SpaceTimeGalerkin, SpaceTimeGalerkinCache, ansatz, coupling, total_free_coefficients

# the initial guess: the roles and the fit methods
include("initial_guess/fit_methods.jl")
include("initial_guess/guess.jl")

# The fixed-boundary coupling's methods dispatch on the network's block: the coupling's types come
# before the network, and its methods after it.
include("couplings/fixed_boundary_types.jl")

# the fixed-boundary network, which the coupling's carrier and the guess hooks extend
include("ansatz/network.jl")

include("couplings/fixed_boundary.jl")
export FixedBoundaryNetwork, FixedBoundary

# the couplings
include("couplings/coefficient_restriction.jl")
export CoefficientRestriction

include("couplings/weak_multipliers.jl")
export WeakInitialCondition, WeakInitialAndBoundaryConditions

include("couplings/hard_constraint_lifting.jl")
export HardConstraintLifting

# the co-moving periodic spline ansatz (pairs with CoefficientRestriction)
include("ansatz/comoving_spline.jl")
export CoMovingSplineAnsatz

# the hard-boundary spatial ELM ansatz (pairs with CoefficientRestriction)
include("ansatz/spatial_elm.jl")
export SpatialELMAnsatz, InflowOutflow

# the warped spline ansatz, a co-moving coordinate warp with mesh inertia, and its tangent-adjoint
# coupling of the doubled-field transport density
include("ansatz/warped_spline.jl")
export WarpedSplineAnsatz

include("couplings/tangent_adjoint.jl")
export TangentAdjoint

# the discontinuous space-time cells and the flux multipliers that couple them, after the types of
# the ansätze and of the couplings that refuse every other partner
include("ansatz/cell_ansatz.jl")
export CellAnsatz, CharacteristicPair

include("couplings/face_multipliers.jl")
export FaceMultipliers

# the 2+1D fibred space-time ansatz and base-potential Schur-complement coupling
include("ansatz/fibred_spline.jl")
export FibredSpaceTimeAnsatz, resonant_velocity_mesh

include("couplings/fibred_schur.jl")
export FibredSchurCoupling

# the 1D1V, 2D2V, and 3D3V Low Lagrangian flow-map ansätze and variational coupling
include("ansatz/low_flowmap.jl")
export LowFlowMapAnsatz

include("ansatz/low_flowmap_2d.jl")
export LowFlowMap2DAnsatz

include("ansatz/low_flowmap_3d.jl")
export LowFlowMap3DAnsatz

include("couplings/low_variational.jl")
export LowVariationalCoupling

include("couplings/low_variational_2d.jl")
include("couplings/low_variational_3d.jl")

# the count guards of the Vlasov constructors and the normal quantile of their particle loadings
include("core/particle_loading.jl")

# the exact Hamiltonian splitting of 1D2V Vlasov–Maxwell with Fourier fields
include("couplings/vlasov_maxwell_splitting.jl")
export VlasovMaxwellSplitting

# the 1D1V Fourier-field particle ansatz, its samplers and its generating-function couplings
include("ansatz/vlasov_genfun.jl")
export GeneratingFunctionVlasovAnsatz, HaltonSampler, QuietStartSampler, sample_particles

include("couplings/vlasov_genfun.jl")
export ComposedFlowMapVlasov, PoincareGeneratingVlasov, Type2GeneratingVlasov

# the gauge-fixed variational functional tensor train of a separable problem, with its own integrate
include("ansatz/variational_ftt.jl")
export VariationalFTTAnsatz

# the local-zoom pullback of a Dirichlet sine basis of a separable problem, on the same integrate
include("ansatz/zoom_composed.jl")
export ZoomComposedAnsatz

# the 1D1V classical Koopman–van Hove wavefunction on a rational-Chebyshev basis
include("ansatz/rational_chebyshev_kvh.jl")
export RationalChebyshevKvHAnsatz

export Continuation, FitTo, Projection, InitialCondition, PreviousSlab
export ExactSolution, TargetFunction
export default_fit

# the integrator shell
include("core/integrate.jl")
export integrate, top_trace, solve_stats

# the baselines, which the diagnostics report on like any other method
include("baselines/box_scheme.jl")
export BoxScheme, box_grid, box_quadrature_weights

# first-order multisymplectic box integrators on `MultisymplecticPDEProblem`
include("integrators/multisymplectic_box.jl")
export EulerBoxScheme

# arbitrary-order multisymplectic Runge–Kutta integrators on `MultisymplecticPDEProblem`
include("integrators/multisymplectic_rk.jl")
export GaussLegendreMRK, LobattoIIIAIIIBMRK

# exact structural Jacobian sparsity patterns for sparse AD and sparse direct LU
include("core/sparsity.jl")

# the method of lines of a nested symbolic chain
include("ansatz/nested_symbolic.jl")
export NestedSymbolicAnsatz, fit_parameters

# the moving atoms of a method of lines: Gaussian wavepackets and a breather
include("ansatz/moving_atoms.jl")
export MovingAtomAnsatz

# the families of densities on a leaf of a scalar law, and the periodic sum of an atom's primitive
include("ansatz/leaf_ansatz.jl")
export LeafAnsatz, primitive, periodic_sum
public density, variation

include("core/method_of_lines.jl")
export MethodOfLines

# the integrator of a scalar law on a leaf, and the checks of its start and of its steps
include("core/leaf_method.jl")
include("core/leaf_checks.jl")
export LeafMethod
public mass

# the slab of a nested symbolic chain with a tangent-space Legendre bubble
include("core/tangent_bubble.jl")
export TangentBubbleMethod

# the diagnostics
include("diagnostics.jl")
export energy_density, energy_error, momentum_error, solution_error, solution_data,
       noether_charge,
       benchmark_panels, multisymplectic_residual,
       multisymplectic_two_forms, multisymplectic_energy_density,
       multisymplectic_energy_flux, multisymplectic_momentum_density,
       multisymplectic_momentum_flux, local_conservation_residuals,
       symplecticity_defect, legendre_nondegeneracy, saddle_inf_sup,
       normal_manifold_residual, caustic_margin, gauge_nullity_audit,
       pareto_frontier_summary

# the plotting API, implemented in the `MultisymplecticIntegratorsPlots` extension
include("plots.jl")

end
