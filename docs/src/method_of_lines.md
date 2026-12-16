```@meta
CurrentModule = MultisymplecticIntegrators
```

# The method of lines

A [`NestedSymbolicAnsatz`](@ref) writes the field as a chain of AbstractNeuralNetworks applied to
an embedding of `x`, `u(t, x) = chain(embed(x); θ(t))`, with time-dependent parameters `θ`. The
embedding follows the boundary: `Free()` passes `x`, `Dirichlet()` multiplies the chain by a bubble
that vanishes at both ends, and `Periodic()` feeds the features `cos kφ, sin kφ` of the listed
modes. [`MethodOfLines`](@ref) integrates `θ` by the midpoint discrete action of the averaged
Lagrangian over a composite Gauss rule of nodes `x_r` and weights `w_r`,
`L̄(θ, θ̇, t) = Σ_r w_r [L(u_r, v_r, w_r, p(x_r)) + f(t, x_r) · u_r] + A(θ, θ̇)`, with `u_r`, its
velocity `v_r` and its slope `w_r` at `x_r`, the problem's parameters `p(x_r)` at `x_r`, its forcing
`f` and an anchor `A` of weight `μ`, kinetic or positional, on the nonlinear parameters of the
chain. Its momentum `p = ∂L̄/∂θ̇` starts from the least-squares fit of the initial velocity. With
`gauge_check = true`, the default, the cache refuses a chain whose tangent map `∂u/∂θ` is
rank-deficient at the initial parameters.
[`fit_parameters`](@ref) fits the initial parameters to the problem's initial data.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = [
    "src/ansatz/nested_symbolic.jl",
    "src/core/method_of_lines.jl"
]
```
