```@meta
CurrentModule = MultisymplecticIntegrators
```

# The ansatz families

The space-time ansätze: the tensor B-spline basis, the co-moving periodic B-spline basis, the
fibred space-time B-spline basis, the Low Lagrangian flow-map ansatz, the networks and the symbolic
field. The fibred and the Low ansätze have an `integrate` method of their own. Each other ansatz
keeps its own block in the slab cache and supplies the seam functions that the page *The slab
seam* describes.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = [
    "src/ansatz/comoving_spline.jl",
    "src/ansatz/fibred_spline.jl",
    "src/ansatz/low_flowmap.jl",
    "src/ansatz/low_flowmap_2d.jl",
    "src/ansatz/low_flowmap_3d.jl",
    "src/ansatz/network.jl",
    "src/ansatz/spatial_elm.jl",
    "src/ansatz/symbolic.jl",
    "src/ansatz/tensor_bspline.jl"
]
```
