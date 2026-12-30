using ParallelTestRunner
using MultisymplecticIntegrators

const TESTS = [
    "core" => [
        "Lagrangian density" => "problems/lagrangian_density.jl",
        "Lagrangian problem" => "problems/lagrangian_problem.jl",
        "Multisymplectic problem" => "problems/multisymplectic_problem.jl",
        "Scalar law" => "problems/scalar_law.jl",
        "Linear transport" => "problems/linear_transport.jl",
        "Sine-Gordon" => "problems/sine_gordon.jl",
        "Linear layer" => "problems/linear_layer.jl",
        "Periodic vector wave" => "problems/periodic_vector_wave.jl",
        "Fibred parity Vlasov" => "problems/fibred_parity_vlasov.jl",
        "Low Vlasov 1D1V" => "problems/low_vlasov_1d1v.jl",
        "Low Vlasov 2D2V" => "problems/low_vlasov_2d2v.jl",
        "Vlasov–Maxwell 1D2V" => "problems/vlasov_maxwell_1d2v.jl",
        "Space-dependent and periodic" => "problems/space_dependent_and_periodic.jl",
        "Vector wave" => "problems/vector_wave.jl",
        "Separable Lagrangian problem" => "problems/separable_problem.jl",
        "Coefficient restriction" => "couplings/coefficient_restriction.jl",
        "Round-off bound" => "core/roundoff.jl",
        "Weak form tabulation" => "core/weak_form.jl",
        "Coupling seam" => "core/slab_integrator.jl",
        "Initial guess" => "initial_guess/guess.jl",
        "Integrator shell" => "integration/integrator_shell.jl",
        "GeometricSolvers methods" => "integration/geometric_solvers.jl",
        "Step outcome" => "integration/step_outcome.jl",
        "Archives" => "integration/archives.jl",
        "Registry" => "integration/registry.jl",
        "Box scheme" => "baselines/box_scheme.jl",
        "Diagnostics" => "diagnostics.jl"
    ],
    "quality" => [
        "Aqua" => "quality/aqua.jl",
        "Explicit imports" => "quality/explicit_imports.jl",
        "Sources and docstrings" => "quality/sources.jl",
        "Inference" => "quality/inference.jl",
        "JET" => "quality/jet.jl",
        "Interface conformance" => "quality/interface.jl",
        "Size-scaling allocations" => "quality/allocations.jl",
        "Plotting" => "plots.jl"
    ],
    "slow" => [
        "Benchmark matrix" => "integration/benchmark.jl",
        "Benchmark matrix: failures" => "integration/benchmark_failures.jl",
        "Unconverged steps" => "integration/unconverged_steps.jl",
        "Separable wide atoms" => "integration/separable_wide_atoms.jl",
        "Leaf baselines" => "integration/leaf_baselines.jl",
        "Cell comparison" => "integration/cell_comparison.jl",
        "Generating-function Vlasov 1D1V" => "problems/vlasov_genfun_1d1v.jl",
        "Generating-function Vlasov 2D2V" => "problems/vlasov_genfun_2d2v.jl",
        "Generating-function Vlasov 3D3V" => "problems/vlasov_genfun_3d3v.jl",
        "Low Vlasov 3D3V" => "problems/low_vlasov_3d3v.jl",
        "Sparse Jacobian and sum-factorized slab" => "core/slab_sparse_and_sumfact.jl",
        "Multisymplectic box schemes" => "integrators/multisymplectic_box.jl",
        "Multisymplectic RK schemes" => "integrators/multisymplectic_rk.jl",
        "Multisymplectic comparison" => "integration/multisymplectic_comparison.jl"
    ],
    "ansatz" => [
        "Tensor B-spline ansatz" => "ansatz/tensor_bspline.jl",
        "Co-moving spline ansatz" => "ansatz/comoving_spline.jl",
        "Warped spline ansatz" => "ansatz/warped_spline.jl",
        "Network ansatz" => "ansatz/network.jl",
        "Spatial ELM ansatz" => "ansatz/spatial_elm.jl",
        "Cell ansatz" => "ansatz/cell_ansatz.jl",
        "Variational functional tensor train" => "ansatz/variational_ftt.jl",
        "Zoom-composed ansatz" => "ansatz/zoom_composed.jl",
        "Rational-Chebyshev KvH ansatz" => "ansatz/rational_chebyshev_kvh.jl",
        "Nested symbolic ansatz" => "ansatz/nested_symbolic.jl",
        "Nested symbolic ansatz: derivatives" => "ansatz/nested_symbolic_derivatives.jl",
        "Moving-atom ansatz" => "ansatz/moving_atoms.jl",
        "Leaf ansatz" => "ansatz/leaf_ansatz.jl",
        "Leaf method" => "core/leaf_method.jl",
        "Leaf method: runs" => "core/leaf_runs.jl",
        "Tangent bubble method" => "ansatz/tangent_bubble.jl"
    ],
    "couplings" => [
        "Weak multipliers" => "couplings/weak_multipliers.jl",
        "Face multipliers" => "couplings/face_multipliers.jl",
        "Hard constraint lifting" => "couplings/hard_constraint_lifting.jl",
        "Fixed boundary: gradient" => "couplings/fixed_boundary_gradient.jl",
        "Fixed boundary: Jacobian" => "couplings/fixed_boundary_jacobian.jl",
        "Fixed boundary: steps" => "couplings/fixed_boundary_steps.jl",
        "Fixed boundary" => "couplings/fixed_boundary.jl",
        "Low variational 1D1V guards" => "couplings/low_variational.jl",
        "Low variational 2D2V guards" => "couplings/low_variational_2d.jl",
        "Vlasov–Maxwell splitting guards" => "couplings/vlasov_maxwell_splitting.jl"
    ],
    "verification" => [
        "Property: generated problems" => "verification/properties/generator.jl",
        "Property: gradient" => "verification/properties/gradient.jl",
        "Property: Jacobian" => "verification/properties/jacobian.jl",
        "Property: linear control" => "verification/properties/linear_control.jl",
        "Property: Noether charge" => "verification/properties/noether.jl",
        "Property: symmetry" => "verification/properties/symmetry.jl",
        "Manufactured solutions" => "verification/manufactured.jl",
        "Multisymplectic residual" => "verification/multisymplectic_residual.jl",
        "Spatial ELM ansatz: verification" => "verification/spatial_elm.jl",
        "Long-time energy" => "verification/long_time_energy.jl",
        "Leaf method: transport" => "verification/leaf_transport.jl",
        "Leaf method: Burgers" => "verification/leaf_burgers.jl",
        "Leaf method: Korteweg–de Vries" => "verification/leaf_kdv.jl",
        "Leaf method: structure" => "verification/leaf_structure.jl",
        "Leaf method: long time" => "verification/leaf_long_time.jl"
    ]
]

const SELECTED = filter(!startswith("--"), ARGS)
const GROUPS = isempty(SELECTED) ?
               ["core", "quality", "slow", "ansatz", "couplings", "verification"] :
               SELECTED
const UNKNOWN = setdiff(SELECTED, first.(TESTS))
isempty(UNKNOWN) ||
    error("no test group ", join(UNKNOWN, ", "), " in runtests.jl; its groups are ",
        join(first.(TESTS), ", "))

runtests(MultisymplecticIntegrators, filter(startswith("--"), ARGS);
    testsuite = Dict(label => :(include($(joinpath(@__DIR__, path))))
    for (group, files) in TESTS if group in GROUPS for (label, path) in files),
    serial = [label for (group, files) in TESTS if group in ("metal", "cuda")
              for (label, _) in files],
    serial_position = :after,
    retries = 0,
    exeflags = ["--threads=$(Threads.nthreads())"],
    max_default_jobs = max(1, Sys.CPU_THREADS ÷ Threads.nthreads()))
