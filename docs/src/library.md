```@meta
CurrentModule = MultisymplecticIntegrators
```

# MultisymplecticIntegrators Library Functions

The abstract types, the weak form, the slab core with its integrator shell, and the box-scheme
baseline.

The manual is split by source layer, so that no generated page grows without bound: this page holds
`methods.jl`, `core/` but for `core/roundoff.jl`, `core/method_of_lines.jl`,
`core/tangent_bubble.jl`, `core/leaf_method.jl` and `core/leaf_checks.jl`, and `baselines/`;
the page *The round-off bound* holds `core/roundoff.jl`; the page *The ansatz families* holds
`ansatz/` except `ansatz/rational_chebyshev_kvh.jl`, which *The Koopman–van Hove wavefunction*
holds, `ansatz/variational_ftt.jl`, which *The variational functional tensor train* holds,
`ansatz/zoom_composed.jl`, which *The zoom-composed ansatz* holds, `ansatz/spatial_elm.jl`, which
*The spatial ELM ansatz* holds, `ansatz/cell_ansatz.jl`, `ansatz/warped_spline.jl`,
`ansatz/nested_symbolic.jl`, `ansatz/moving_atoms.jl` and `ansatz/leaf_ansatz.jl`;
*The space-time cells* holds `ansatz/cell_ansatz.jl` and `couplings/face_multipliers.jl`;
*The warped spline ansatz* holds
`ansatz/warped_spline.jl` and `couplings/tangent_adjoint.jl`; *The method of lines* holds
`ansatz/nested_symbolic.jl`, `core/method_of_lines.jl` and `core/tangent_bubble.jl`;
*The moving-atom ansatz* holds `ansatz/moving_atoms.jl`; *Scalar laws and families on a leaf*
holds `problems/scalar_law.jl`, `ansatz/leaf_ansatz.jl`, `core/leaf_method.jl` and
`core/leaf_checks.jl`; *Couplings and initial guesses* holds
`couplings/` except `couplings/tangent_adjoint.jl` and `couplings/face_multipliers.jl`, and
`initial_guess/`;
*Multisymplectic integrators* holds
`integrators/multisymplectic_box.jl`; *Multisymplectic Runge–Kutta integrators* holds
`integrators/multisymplectic_rk.jl`; *Example problems and figures* holds
the rest of the problem layer, the submodules of the example problems and the figures; and
*Diagnostics* holds `diagnostics.jl`.
The page *The slab seam* says how the parts of the slab integrator fit together.

Each block that documents the top-level module names the source files of its layer, and Documenter
matches a file by the end of its path, so a source file that no block names leaves its docstrings
out of the manual, which the build reports.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/methods.jl", "src/core/integrate.jl", "src/core/slab_integrator.jl",
    "src/core/sparsity.jl", "src/core/weak_form.jl"]
```

The baseline every other method is compared against is a `SpaceTimeMethod` of its own: the
Preissmann box scheme of a density's first-order form, the class of densities it admits, its cache
and its energy at the midpoints of the boxes between the nodes of the output grid.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/baselines/box_scheme.jl"]
```
