```@meta
CurrentModule = MultisymplecticIntegrators
```

# The ansatz families

The space-time ansätze: the tensor B-spline basis, the co-moving periodic B-spline basis, the
fibred space-time B-spline basis, the Low Lagrangian flow-map ansatz, the generating-function
Vlasov ansatz, the fixed-boundary network and the symbolic field. The fibred, the Low and the
generating-function Vlasov ansätze have an `integrate` method of their own. Each other ansatz
keeps its own block in the slab cache and supplies the seam functions that the page *The slab
seam* describes.

## The generating-function Vlasov ansatz

`GeneratingFunctionVlasovAnsatz` puts the potential of a 1D1V `LowVlasovProblem`, a
`LowVlasov2DProblem` or a `LowVlasov3DProblem` on a Fourier series of integer wavevector modes,
and the distribution on a frozen particle quadrature, with no phase-space grid. The keyword
`modes` gives the modes as integer tuples of the length of the problem's dimension. The keyword
`nmodes` gives the modes `1, …, nmodes` of a 1D problem only: `integrate` refuses it on a 2D or a
3D problem. With neither keyword, a 1D problem takes six modes and a 2D or a 3D problem its
default modes. Its particles come from `sample_particles(sampler, problem)`: the
reflection-paired `HaltonSampler` or, in 1D only, the stratified `QuietStartSampler`, each with a
normal velocity proposal centred at the midpoint of `vspan`, or a sampler of the caller's own with
a `sample_particles` method. The two samplers give each node the weight `f₀ / g` at its own node,
scaled so that the weights sum to the length of `xspan`, or to the volume of the spatial box in
2D and 3D; a sampler of the caller's own chooses its weights, and `integrate` uses them as they
are. The ansatz has an `integrate` method of its own, with one of the couplings of the page
*Couplings and initial guesses*.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = [
    "src/ansatz/comoving_spline.jl",
    "src/ansatz/fibred_spline.jl",
    "src/ansatz/low_flowmap.jl",
    "src/ansatz/low_flowmap_2d.jl",
    "src/ansatz/low_flowmap_3d.jl",
    "src/ansatz/network.jl",
    "src/ansatz/symbolic.jl",
    "src/ansatz/tensor_bspline.jl",
    "src/ansatz/vlasov_genfun.jl"
]
```
