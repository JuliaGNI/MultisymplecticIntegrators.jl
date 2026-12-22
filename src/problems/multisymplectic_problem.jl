"""
    MultisymplecticEquation{P} <: GeometricEquation

The equation of a first-order multisymplectic PDE `K z_t + L z_x = ∇S(z)` in one space dimension,
with parameters of type `P`.

The structure matrices and Hamiltonian live on [`MultisymplecticPDEProblem`](@ref); this type
supplies the equation type required by `GeometricProblem`.
"""
struct MultisymplecticEquation{P} <: GeometricEquation{NullInvariants, P, NullPeriodicity} end

periodicity(::MultisymplecticEquation) = NullPeriodicity()

"""
    MultisymplecticHamiltonian(S_expr, z_vars; params = NamedTuple())

The multisymplectic Hamiltonian `S(z; params)` of a first-order PDE `K z_t + L z_x = ∇S(z)` on a
state vector `z ∈ ℝⁿ`, together with its compiled out-of-place gradient [`gradient_S`](@ref) and
allocation-free in-place gradient [`gradient_S!`](@ref).

`S_expr` and the elements of `z_vars` are symbolic expressions from `Symbolics`. Both `S` and `∇S`
are compiled once with vector-argument `Symbolics.build_function(…; expression = Val(false))`, and
parameters are resolved statically from the `Names` type parameter. Element types (`Float32`,
`Float64`, `BigFloat`, and `ForwardDiff.Dual`) are preserved without silent upcast; use exact
integers or rationals (rather than `Float64` literals) in `S_expr` when evaluating in `Float32`.

Throws `ArgumentError` if `z_vars` is empty, contains non-variables or duplicates, if parameter
names contain duplicates or collide with `z_vars`, or if invalid types are passed at construction
or evaluation time.
"""
struct MultisymplecticHamiltonian{ST, GO, GI, NT, PT, Names, LT}
    S::ST
    grad_oop::GO
    grad_iip!::GI
    n::Int
    names::NT
    params::PT
    linear::Bool
    function MultisymplecticHamiltonian(S::ST, grad_oop::GO, grad_iip!::GI, n::Int,
            names::NT, params::PT, linear::Bool,
            ::Type{LT} = Union{}) where {ST, GO, GI, NT, PT, LT}
        n ≥ 1 || throw(ArgumentError(
            "MultisymplecticHamiltonian: state dimension n must be ≥ 1, got $n"))
        name_tuple = Tuple(Symbol(nm) for nm in names)
        length(unique(name_tuple)) == length(name_tuple) || throw(ArgumentError(
            "MultisymplecticHamiltonian: duplicate parameter names in $name_tuple"))
        return new{ST, GO, GI, NT, PT, name_tuple, LT}(
            S, grad_oop, grad_iip!, n, names, params, linear)
    end
end

function _expr_float_type(ex)
    ex isa AbstractFloat && return typeof(ex)
    if ex isa Expr
        Tacc = Union{}
        for a in ex.args
            Tacc = promote_type(Tacc, _expr_float_type(a))
        end
        return Tacc
    end
    return Union{}
end

_fn_lit_type(fn) = hasproperty(fn, :body) ? _expr_float_type(fn.body) : Union{}

function _normalize_hamiltonian_params(fn::AbstractString, params::NamedTuple)
    return Tuple(keys(params)), params
end

function _normalize_hamiltonian_params(fn::AbstractString, params)
    if applicable(iterate, params)
        ks = Symbol[]
        vs = Any[]
        for entry in params
            entry isa Pair || throw(ArgumentError(
                "$fn: params must be a NamedTuple or collection of Pairs, got $(typeof(params))"))
            k = Symbol(first(entry))
            k in ks && throw(ArgumentError(
                "$fn: duplicate parameter name :$k"))
            push!(ks, k)
            push!(vs, last(entry))
        end
        nt_names = Tuple(ks)
        return nt_names, NamedTuple{nt_names}(Tuple(vs))
    end
    throw(ArgumentError(
        "$fn: params must be a NamedTuple, got $(typeof(params))"))
end

function MultisymplecticHamiltonian(S_expr, z_vars; params = NamedTuple())
    z_vec = collect(z_vars)
    isempty(z_vec) && throw(ArgumentError(
        "MultisymplecticHamiltonian: z_vars must be non-empty"))
    n = length(z_vec)
    for zv in z_vec
        vs = Symbolics.get_variables(zv)
        (length(vs) == 1 && isequal(Symbolics.unwrap(first(vs)), Symbolics.unwrap(zv))) ||
            throw(ArgumentError(
                "MultisymplecticHamiltonian: z_vars entry $zv is not a symbolic variable"))
    end
    for i in 1:n, j in (i + 1):n

        isequal(z_vec[i], z_vec[j]) && throw(ArgumentError(
            "MultisymplecticHamiltonian: z_vars contains duplicate variable $(z_vec[i])"))
    end
    names, p_nt = _normalize_hamiltonian_params("MultisymplecticHamiltonian", params)
    _check_real_params("MultisymplecticHamiltonian", values(p_nt))
    psyms = map(name -> Symbolics.variable(name), names)
    for ps in psyms, zv in z_vec

        isequal(zv, ps) && throw(ArgumentError(
            "MultisymplecticHamiltonian: parameter name $ps collides with state variable $zv"))
    end
    grad_expr = [Symbolics.derivative(S_expr, zi) for zi in z_vec]
    linear = _is_linear_gradient(grad_expr, z_vec)
    S_fn = Symbolics.build_function(S_expr, z_vec, psyms...; expression = Val(false))
    grad_oop, grad_iip! = Symbolics.build_function(
        grad_expr, z_vec, psyms...; expression = Val(false))
    LT = _fn_lit_type(grad_iip!)
    return MultisymplecticHamiltonian(
        S_fn, grad_oop, grad_iip!, n, names, p_nt, linear, LT)
end

function _is_sym_zero(expr)
    iszero(expr) && return true
    return iszero(Symbolics.simplify(expr))
end

function _is_linear_gradient(grad_expr::AbstractVector, z_vec::AbstractVector)
    n = length(z_vec)
    for i in 1:n
        gi = grad_expr[i]
        for j in i:n
            hij = Symbolics.derivative(gi, z_vec[j])
            _is_sym_zero(hij) && continue
            for k in j:n
                hijk = Symbolics.derivative(hij, z_vec[k])
                _is_sym_zero(hijk) || return false
            end
        end
    end
    return true
end

"""
    is_linear_hamiltonian(H) -> Bool

Whether the gradient `∇S(z)` of `H` is affine in `z` (equivalently, whether `S(z)` is at most
quadratic in `z` so that all third derivatives vanish identically).
"""
is_linear_hamiltonian(H::MultisymplecticHamiltonian) = H.linear
is_linear_hamiltonian(::Any) = false

@inline function _hamiltonian_param_values(
        ::MultisymplecticHamiltonian{ST, GO, GI, NT, PT, Names},
        params::NamedTuple) where {ST, GO, GI, NT, PT, Names}
    return Tuple(NamedTuple{Names}(params))
end

function _hamiltonian_param_values(::MultisymplecticHamiltonian, params)
    throw(ArgumentError(
        "MultisymplecticHamiltonian: params must be a NamedTuple, got $(typeof(params))"))
end

@inline _check_real_params(::AbstractString, ::Tuple{}) = Union{}
@inline function _check_real_params(fn::AbstractString, pvals::Tuple)
    x = first(pvals)
    x isa Bool && throw(ArgumentError("$fn: Bool parameter values are not supported"))
    x isa Real || throw(ArgumentError(
        "$fn: expected real numeric parameter values, got $(typeof(x))"))
    return promote_type(typeof(x), _check_real_params(fn, Base.tail(pvals)))
end

function (H::MultisymplecticHamiltonian)(z::AbstractVector, params = H.params)
    Base.require_one_based_indexing(z)
    length(z) == H.n || throw(DimensionMismatch(
        "MultisymplecticHamiltonian: z has length $(length(z)), expected $(H.n)"))
    Tz = _audit_raw_eltype("MultisymplecticHamiltonian", z)
    pvals = _hamiltonian_param_values(H, params)
    Tp = _check_real_params("MultisymplecticHamiltonian", pvals)
    val = H.S(z, pvals...)
    T_out = promote_type(typeof(val), float(promote_type(Tz, Tp)))
    return convert(T_out, val)
end

"""
    gradient_S(H, z, params = H.params) -> Vector

Evaluate the gradient `∇S(z)` of a [`MultisymplecticHamiltonian`](@ref) out of place, preserving
the element type of `z` and `params` without silent upcast (including when symbolic derivatives
simplify to integer literals).

Throws `DimensionMismatch` if `length(z) != H.n` and `ArgumentError` on non-1-based indexing or
`Bool`/non-real inputs.
"""
function gradient_S(H::MultisymplecticHamiltonian, z::AbstractVector, params = H.params)
    Base.require_one_based_indexing(z)
    length(z) == H.n || throw(DimensionMismatch(
        "gradient_S: z has length $(length(z)), expected $(H.n)"))
    Tz = _audit_raw_eltype("gradient_S", z)
    pvals = _hamiltonian_param_values(H, params)
    Tp = _check_real_params("gradient_S", pvals)
    raw = H.grad_oop(z, pvals...)
    T_out = promote_type(eltype(raw), float(promote_type(Tz, Tp)))
    return eltype(raw) === T_out ? raw : convert(Vector{T_out}, raw)
end

"""
    gradient_S!(g, H, z, params = H.params) -> g

Evaluate the gradient `∇S(z)` of a [`MultisymplecticHamiltonian`](@ref) into the preallocated
vector `g` with zero heap allocations on warm calls.

Validates all preconditions before writing to `g`: throws `DimensionMismatch` if `length(z) != H.n`
or `length(g) != H.n`, and `ArgumentError` if `g` or `z` is not 1-based, if `Base.mightalias(g, z)`
is true, if any input is `Bool` or non-real, or if `eltype(g)` would silently narrow the promoted
type of `z`, `params`, and any floating-point literals embedded in `∇S`.
"""
function gradient_S!(g::AbstractVector,
        H::MultisymplecticHamiltonian{ST, GO, GI, NT, PT, Names, LT},
        z::AbstractVector, params = H.params) where {ST, GO, GI, NT, PT, Names, LT}
    Base.require_one_based_indexing(g, z)
    length(z) == H.n || throw(DimensionMismatch(
        "gradient_S!: z has length $(length(z)), expected $(H.n)"))
    length(g) == H.n || throw(DimensionMismatch(
        "gradient_S!: g has length $(length(g)), expected $(H.n)"))
    mightalias(g, z) && throw(ArgumentError(
        "gradient_S!: output buffer g must not alias input z"))
    Eg = eltype(g)
    Eg === Bool && throw(ArgumentError(
        "gradient_S!: output buffer g must not have Bool element type"))
    (isconcretetype(Eg) && Eg <: Real) || throw(ArgumentError(
        "gradient_S!: output buffer g must have a concrete real element type, got $Eg"))
    Tz = _audit_raw_eltype("gradient_S!", z)
    pvals = _hamiltonian_param_values(H, params)
    Tp = _check_real_params("gradient_S!", pvals)
    Treq = float(promote_type(Tz, Tp, LT))
    promote_type(Eg, Treq) === Eg || throw(ArgumentError(
        "gradient_S!: output buffer element type $Eg would silently narrow input type $Treq"))
    H.grad_iip!(g, z, pvals...)
    return g
end

function Base.show(io::IO, H::MultisymplecticHamiltonian)
    print(io, "MultisymplecticHamiltonian(n = ", H.n, ", linear = ", H.linear,
        ", params = ", H.names, ")")
end

# ---- MultisymplecticPDEProblem -----------------------------------------------

struct _ValidatedMS end

"""
    MultisymplecticPDEProblem(K, L, hamiltonian; D = 1, bc = :periodic, ics_function,
                              bcs_function = nothing, solutions = nothing, timespan,
                              timestep, xspan, xstep, params = ..., forcing = nothing)

A first-order multisymplectic PDE in one space dimension,

```math
K z_t + L z_x = \\nabla_z S(z) + f(t, x),
```

with skew-symmetric structure matrices `K, L ∈ ℝⁿˣⁿ`, Hamiltonian `S` (typically a
[`MultisymplecticHamiltonian`](@ref)), boundary condition `bc ∈ (:periodic, :dirichlet)`, and
generic concrete floating-point element type `T` (`Float32`, `Float64`, `BigFloat`; `Float16` is
refused).

`ics_function(x, params)` returns a `(length(x), n)` matrix of initial states on the spatial grid
`x`. For `bc === :dirichlet`, `bcs_function(t, params)` is required and returns
`(left = …, right = …)` of finite real length-`n` vectors. `solutions` is `nothing` or a callable
`(t, x, params)` returning a length-`n` vector at scalar `x` and a component-major vector of length
`length(x) * n` at vector `x`. `forcing` is `nothing` or a callable `(t, x, params)` returning a
length-`n` collection of finite real numbers.

`K`, `L`, and the evaluated `ics` are copied into fresh `Matrix{T}` storage on construction so
mutating caller arrays cannot modify the problem. `periodicity(problem)` returns
`(z = NullPeriodicity(),)` and `initialstate(problem)` returns
`State(t0, (z = AlgebraicVariable(vec(copy(problem.ics))),))` so `GeometricSolution(problem)`
constructs cleanly.
"""
struct MultisymplecticPDEProblem{T <: AbstractFloat, PT, HT, ICT, BCT, SOT, FT} <:
       GeometricProblem{MultisymplecticEquation{PT}, T, T}
    K::Matrix{T}
    L::Matrix{T}
    hamiltonian::HT
    params::PT
    D::Int
    bc::Symbol
    ics_function::ICT
    bcs_function::BCT
    solutions::SOT
    ics::Matrix{T}
    timespan::NTuple{2, T}
    timestep::T
    xspan::NTuple{2, T}
    xstep::T
    forcing::FT

    function MultisymplecticPDEProblem{T, PT, HT, ICT, BCT, SOT, FT}(
            ::_ValidatedMS, K::Matrix{T}, L::Matrix{T}, hamiltonian::HT, params::PT,
            D::Int, bc::Symbol, ics_function::ICT, bcs_function::BCT, solutions::SOT,
            ics::Matrix{T}, timespan::NTuple{2, T}, timestep::T, xspan::NTuple{2, T},
            xstep::T, forcing::FT) where {T <: AbstractFloat, PT, HT, ICT, BCT, SOT, FT}
        return new{T, PT, HT, ICT, BCT, SOT, FT}(
            K, L, hamiltonian, params, D, bc, ics_function, bcs_function,
            solutions, ics, timespan, timestep, xspan, xstep, forcing)
    end

    function MultisymplecticPDEProblem{T, PT, HT, ICT, BCT, SOT, FT}(
            K::Matrix{T}, L::Matrix{T}, hamiltonian::HT, params::PT, D::Int, bc::Symbol,
            ics_function::ICT, bcs_function::BCT, solutions::SOT, ics::Matrix{T},
            timespan::NTuple{2, T}, timestep::T, xspan::NTuple{2, T}, xstep::T,
            forcing::FT) where {T <: AbstractFloat, PT, HT, ICT, BCT, SOT, FT}
        D_int, tspan, xsp, h, xh, grid = _validate_ms_geometry(
            T, D, bc, timespan, timestep, xspan, xstep)
        K_mat, L_mat, n = _validate_ms_matrices(T, K, L, hamiltonian)
        _check_ms_dirichlet_present(bc, bcs_function)
        if bc === :dirichlet
            _check_ms_bcs(T, bcs_function, tspan[1], params, n)
        end
        Base.require_one_based_indexing(ics)
        size(ics) == (length(grid), n) || throw(DimensionMismatch(
            "MultisymplecticPDEProblem: ics has size $(size(ics)), expected ($(length(grid)), $n)"))
        ics_mat = _copy_finite_real_matrix(T, "MultisymplecticPDEProblem", "ics", ics)
        forcing === nothing || _check_ms_forcing(T, forcing, tspan[1], xsp[1], params, n)
        return new{T, PT, HT, ICT, BCT, SOT, FT}(
            K_mat, L_mat, hamiltonian, params, D_int, bc, ics_function, bcs_function,
            solutions, ics_mat, tspan, h, xsp, xh, forcing)
    end
end

function MultisymplecticPDEProblem(K::Matrix{T}, L::Matrix{T}, hamiltonian::HT,
        params::PT, D::Int, bc::Symbol, ics_function::ICT, bcs_function::BCT,
        solutions::SOT, ics::Matrix{T}, timespan::NTuple{2, T}, timestep::T,
        xspan::NTuple{2, T}, xstep::T,
        forcing::FT) where {T <: AbstractFloat, PT, HT, ICT, BCT, SOT, FT}
    return MultisymplecticPDEProblem{T, PT, HT, ICT, BCT, SOT, FT}(
        K, L, hamiltonian, params, D, bc, ics_function, bcs_function,
        solutions, ics, timespan, timestep, xspan, xstep, forcing)
end

_hamiltonian_params(H::MultisymplecticHamiltonian) = H.params
_hamiltonian_params(H) = hasproperty(H, :params) ? H.params : NamedTuple()

function _ms_interval(::Type{T}, span, name::Symbol) where {T <: AbstractFloat}
    length(span) == 2 || throw(ArgumentError(
        "MultisymplecticPDEProblem: $name must hold two values, got $span"))
    a_raw, b_raw = span[1], span[2]
    for v in (a_raw, b_raw)
        v isa Bool && throw(ArgumentError(
            "MultisymplecticPDEProblem: $name must not contain Bool entries"))
        (v isa Real && !(v isa Dual)) || throw(ArgumentError(
            "MultisymplecticPDEProblem: $name must contain real numbers, got $(typeof(v))"))
    end
    a, b = convert(T, a_raw), convert(T, b_raw)
    (isfinite(a) && isfinite(b) && isfinite(b - a)) || throw(ArgumentError(
        "MultisymplecticPDEProblem: $name must be finite, got ($a, $b)"))
    a < b || throw(ArgumentError(
        "MultisymplecticPDEProblem: $name must increase, got ($a, $b)"))
    return (a, b)
end

function _ms_step(::Type{T}, step_raw, name::Symbol) where {T <: AbstractFloat}
    step_raw isa Bool && throw(ArgumentError(
        "MultisymplecticPDEProblem: $name must not be Bool"))
    (step_raw isa Real && !(step_raw isa Dual)) || throw(ArgumentError(
        "MultisymplecticPDEProblem: $name must be a real number, got $(typeof(step_raw))"))
    h = convert(T, step_raw)
    (isfinite(h) && h > zero(T)) || throw(ArgumentError(
        "MultisymplecticPDEProblem: $name must be finite and positive, got $h"))
    return h
end

function _copy_finite_real_matrix(
        ::Type{T}, fn::AbstractString, name::AbstractString,
        M::AbstractMatrix) where {
        T <: AbstractFloat}
    Base.require_one_based_indexing(M)
    m, n = size(M)
    out = Matrix{T}(undef, m, n)
    for j in 1:n, i in 1:m

        x = M[i, j]
        x isa Bool && throw(ArgumentError("$fn: $name must not contain Bool entries"))
        (x isa Real && !(x isa Dual)) || throw(ArgumentError(
            "$fn: $name must contain real numeric entries, got $(typeof(x))"))
        val = convert(T, x)
        isfinite(val) || throw(ArgumentError("$fn: $name must contain only finite entries"))
        out[i, j] = val
    end
    return out
end

function _check_skew_symmetric(M::Matrix{T}, name::AbstractString) where {T <:
                                                                          AbstractFloat}
    n = size(M, 1)
    scale = zero(T)
    for x in M
        scale = max(scale, abs(x))
    end
    tol = 8 * eps(T) * scale
    for j in 1:n, i in j:n

        s = M[i, j] + M[j, i]
        if abs(s) > tol
            throw(ArgumentError(
                "MultisymplecticPDEProblem: $name must be skew-symmetric (got $name[$i,$j] + $name[$j,$i] = $s)"))
        end
    end
    return nothing
end

function _grid_strictly_increasing(grid)
    for i in 1:(length(grid) - 1)
        grid[i + 1] > grid[i] || return false
    end
    return true
end

function _ms_xgrid(xsp::NTuple{2, T}, xh::T, bc::Symbol) where {T <: AbstractFloat}
    width = xsp[2] - xsp[1]
    intervals = round(width / xh)
    (isfinite(intervals) && intervals < typemax(Int) ÷ 2) || throw(ArgumentError(
        "MultisymplecticPDEProblem: xstep $xh leaves more grid points on xspan $xsp than an Int counts"))
    nc = Int(intervals)
    if bc === :periodic
        nc ≥ 2 || throw(ArgumentError(
            "MultisymplecticPDEProblem: xstep $xh is too large for periodic xspan $xsp (need at least 2 cells, got $nc)"))
        dx = width / nc
        grid = range(xsp[1]; step = dx, length = nc)
        (_grid_strictly_increasing(grid) && last(grid) < xsp[2]) || throw(ArgumentError(
            "MultisymplecticPDEProblem: periodic grid has zero width cells on xspan $xsp with xstep $xh"))
        return grid
    else
        nc ≥ 1 || throw(ArgumentError(
            "MultisymplecticPDEProblem: xstep $xh is too large for dirichlet xspan $xsp (need at least 1 cell, got $nc)"))
        grid = range(xsp[1], xsp[2]; length = nc + 1)
        _grid_strictly_increasing(grid) || throw(ArgumentError(
            "MultisymplecticPDEProblem: dirichlet grid has zero width cells on xspan $xsp with xstep $xh"))
        return grid
    end
end

function _check_ms_finite_real_collection(
        ::Type{T}, v, label::AbstractString, n::Int) where {T <: AbstractFloat}
    v isa AbstractArray && Base.require_one_based_indexing(v)
    if v isa Number || !(applicable(length, v) && applicable(getindex, v, 1))
        throw(ArgumentError(
            "MultisymplecticPDEProblem: $label must be an indexable collection of length $n, got $(typeof(v))"))
    end
    length(v) == n || throw(DimensionMismatch(
        "MultisymplecticPDEProblem: $label has length $(length(v)), expected $n"))
    for x in v
        x isa Bool && throw(ArgumentError(
            "MultisymplecticPDEProblem: $label must not contain Bool entries"))
        (x isa Real && !(x isa Dual)) || throw(ArgumentError(
            "MultisymplecticPDEProblem: $label must contain real numbers, got $(typeof(x))"))
        val = convert(T, x)
        isfinite(val) || throw(ArgumentError(
            "MultisymplecticPDEProblem: $label must contain only finite entries in $T"))
    end
    return nothing
end

function _check_ms_dirichlet_present(bc::Symbol, bcs_function)
    if bc === :dirichlet
        bcs_function === nothing && throw(ArgumentError(
            "MultisymplecticPDEProblem: bc = :dirichlet requires a bcs_function"))
    end
    return nothing
end

function _check_ms_bcs(
        ::Type{T}, bcs_function, t0, params, n::Int) where {T <:
                                                            AbstractFloat}
    bcs = bcs_function(t0, params)
    (hasproperty(bcs, :left) && hasproperty(bcs, :right)) || throw(ArgumentError(
        "MultisymplecticPDEProblem: bcs_function must return a value with left and right fields"))
    _check_ms_finite_real_collection(T, bcs.left, "bcs_function().left", n)
    _check_ms_finite_real_collection(T, bcs.right, "bcs_function().right", n)
    return nothing
end

function _check_ms_forcing(
        ::Type{T}, forcing, t0, x0, params, n::Int) where {T <: AbstractFloat}
    val = forcing(t0, x0, params)
    _check_ms_finite_real_collection(T, val, "forcing", n)
    return nothing
end

function _validate_ms_geometry(::Type{T}, D::Integer, bc, timespan, timestep, xspan,
        xstep) where {T}
    T <: AbstractFloat || throw(ArgumentError(
        "MultisymplecticPDEProblem: the element type of timespan must be a float, got $T"))
    isconcretetype(T) || throw(ArgumentError(
        "MultisymplecticPDEProblem: the element type of timespan must be concrete, got $T"))
    T === Float16 && throw(ArgumentError(
        "MultisymplecticPDEProblem: Float16 problems are not supported"))
    D isa Bool && throw(ArgumentError(
        "MultisymplecticPDEProblem: D must not be Bool"))
    (D ≥ 1 && D ≤ typemax(Int)) || throw(ArgumentError(
        "MultisymplecticPDEProblem: D must be an integer in 1:$(typemax(Int)), got $D"))
    D_int = Int(D)
    (bc === :periodic || bc === :dirichlet) || throw(ArgumentError(
        "MultisymplecticPDEProblem: bc must be :periodic or :dirichlet, got $bc"))

    tspan = _ms_interval(T, timespan, :timespan)
    xsp = _ms_interval(T, xspan, :xspan)
    h = _ms_step(T, timestep, :timestep)
    xh = _ms_step(T, xstep, :xstep)

    dt_steps = (tspan[2] - tspan[1]) / h
    (isfinite(dt_steps) && dt_steps < typemax(Int) ÷ 2) || throw(ArgumentError(
        "MultisymplecticPDEProblem: timespan $tspan holds more steps of timestep $h than an Int counts"))
    ntimesteps(tspan..., h) ≥ 1 || throw(ArgumentError(
        "MultisymplecticPDEProblem: timespan $tspan holds no whole step of timestep $h"))

    grid = _ms_xgrid(xsp, xh, bc)
    return D_int, tspan, xsp, h, xh, grid
end

function _validate_ms_matrices(::Type{T}, K::AbstractMatrix, L::AbstractMatrix,
        hamiltonian) where {T <: AbstractFloat}
    Base.require_one_based_indexing(K, L)
    size(K, 1) == size(K, 2) || throw(DimensionMismatch(
        "MultisymplecticPDEProblem: K must be square, got size $(size(K))"))
    size(L, 1) == size(L, 2) || throw(DimensionMismatch(
        "MultisymplecticPDEProblem: L must be square, got size $(size(L))"))
    size(K) == size(L) || throw(DimensionMismatch(
        "MultisymplecticPDEProblem: K and L must have the same size, got $(size(K)) and $(size(L))"))
    n = size(K, 1)
    n ≥ 1 || throw(ArgumentError(
        "MultisymplecticPDEProblem: structure matrices K and L must be non-empty"))
    if hamiltonian isa MultisymplecticHamiltonian && hamiltonian.n != n
        throw(DimensionMismatch(
            "MultisymplecticPDEProblem: hamiltonian dimension $(hamiltonian.n) does not match structure matrix size $n"))
    end
    K_mat = _copy_finite_real_matrix(T, "MultisymplecticPDEProblem", "K", K)
    L_mat = _copy_finite_real_matrix(T, "MultisymplecticPDEProblem", "L", L)
    _check_skew_symmetric(K_mat, "K")
    _check_skew_symmetric(L_mat, "L")
    return K_mat, L_mat, n
end

function MultisymplecticPDEProblem(K::AbstractMatrix, L::AbstractMatrix, hamiltonian;
        D::Integer = 1,
        bc = :periodic,
        ics_function,
        bcs_function = nothing,
        solutions = nothing,
        timespan,
        timestep,
        xspan,
        xstep,
        params = _hamiltonian_params(hamiltonian),
        forcing = nothing)
    T = eltype(timespan)
    D_int, tspan, xsp, h, xh, grid = _validate_ms_geometry(
        T, D, bc, timespan, timestep, xspan, xstep)
    K_mat, L_mat, n = _validate_ms_matrices(T, K, L, hamiltonian)

    if bc === :dirichlet
        bcs_function === nothing && _check_ms_dirichlet_present(bc, bcs_function)
        bcs_function === nothing || _check_ms_bcs(T, bcs_function, tspan[1], params, n)
    end

    ics_raw = ics_function(collect(grid), params)
    ics_raw isa AbstractMatrix || throw(ArgumentError(
        "MultisymplecticPDEProblem: ics_function must return a matrix of size ($(length(grid)), $n), got $(typeof(ics_raw))"))
    Base.require_one_based_indexing(ics_raw)
    size(ics_raw) == (length(grid), n) || throw(DimensionMismatch(
        "MultisymplecticPDEProblem: ics_function returned size $(size(ics_raw)), expected ($(length(grid)), $n)"))
    ics_mat = _copy_finite_real_matrix(T, "MultisymplecticPDEProblem", "ics", ics_raw)

    forcing === nothing || _check_ms_forcing(T, forcing, tspan[1], xsp[1], params, n)

    return MultisymplecticPDEProblem{T, typeof(params), typeof(hamiltonian),
        typeof(ics_function), typeof(bcs_function), typeof(solutions), typeof(forcing)}(
        _ValidatedMS(), K_mat, L_mat, hamiltonian, params, D_int, bc, ics_function,
        bcs_function, solutions, ics_mat, tspan, h, xsp, xh, forcing)
end

"""
    state_dim(problem::MultisymplecticPDEProblem) -> Int

The dimension `n` of the multisymplectic state vector `z ∈ ℝⁿ`.
"""
state_dim(problem::MultisymplecticPDEProblem) = size(problem.K, 1)

"""
    spatial_bc(problem::MultisymplecticPDEProblem) -> Symbol

The spatial boundary condition of `problem` (`:periodic` or `:dirichlet`).
"""
spatial_bc(problem::MultisymplecticPDEProblem) = problem.bc

"""
    is_periodic(problem::MultisymplecticPDEProblem) -> Bool

Whether `problem` has periodic spatial boundary conditions (`spatial_bc(problem) === :periodic`).
"""
is_periodic(problem::MultisymplecticPDEProblem) = problem.bc === :periodic

"""
    structure_matrices(problem::MultisymplecticPDEProblem) -> (; K, L)

The skew-symmetric structure matrices `(K = problem.K, L = problem.L)` of `problem`.
"""
structure_matrices(problem::MultisymplecticPDEProblem) = (K = problem.K, L = problem.L)

"""
    hamiltonian(problem::MultisymplecticPDEProblem)

The multisymplectic Hamiltonian `S` of `problem`.
"""
hamiltonian(problem::MultisymplecticPDEProblem) = problem.hamiltonian

datatype(::MultisymplecticPDEProblem{T}) where {T} = T
timetype(::MultisymplecticPDEProblem{T}) where {T} = T
arrtype(::MultisymplecticPDEProblem{T}) where {T} = Vector{T}
equation(::MultisymplecticPDEProblem{<:Any, PT}) where {PT} = MultisymplecticEquation{PT}()
equtype(::MultisymplecticPDEProblem{<:Any, PT}) where {PT} = MultisymplecticEquation{PT}

timespan(problem::MultisymplecticPDEProblem) = problem.timespan
timestep(problem::MultisymplecticPDEProblem) = problem.timestep
parameters(problem::MultisymplecticPDEProblem) = problem.params
xspan(problem::MultisymplecticPDEProblem) = problem.xspan
xstep(problem::MultisymplecticPDEProblem) = problem.xstep
components(problem::MultisymplecticPDEProblem) = problem.D
function xgrid(problem::MultisymplecticPDEProblem)
    _ms_xgrid(problem.xspan, problem.xstep, problem.bc)
end

function ntime(problem::MultisymplecticPDEProblem)
    return ntimesteps(problem.timespan..., problem.timestep)
end

periodicity(::MultisymplecticPDEProblem) = (z = NullPeriodicity(),)

function initialstate(problem::MultisymplecticPDEProblem)
    return State(problem.timespan[1], (z = AlgebraicVariable(vec(copy(problem.ics))),))
end

function initial_conditions(problem::MultisymplecticPDEProblem)
    return (t = problem.timespan[1], z = copy(problem.ics))
end

compute_vectorfields!(state, ::MultisymplecticPDEProblem) = nothing

function Base.show(io::IO, problem::MultisymplecticPDEProblem{T}) where {T}
    print(io, "MultisymplecticPDEProblem{$T} (n = $(state_dim(problem)), ")
    print(io, "D = $(problem.D), bc = :$(problem.bc)) on ")
    print(io, "timespan = $(problem.timespan), timestep = $(problem.timestep), ")
    print(io, "xspan = $(problem.xspan), xstep = $(problem.xstep)")
end

# ---- image_basis -------------------------------------------------------------

function _image_basis_eltype(M::AbstractMatrix)
    R = _audit_raw_eltype("image_basis", M)
    return R === Union{} ? Float64 : float(R)
end

function _image_basis_rtol(::Type{T}, rtol, dim_max::Int) where {T <: AbstractFloat}
    rtol === nothing && return T(max(1, dim_max)) * eps(T)
    rtol isa Bool && throw(ArgumentError("image_basis: rtol must not be Bool"))
    (rtol isa Real && !(rtol isa Dual)) || throw(ArgumentError(
        "image_basis: rtol must be a real number, got $(typeof(rtol))"))
    val = convert(T, rtol)
    (isfinite(val) && val ≥ zero(T)) || throw(ArgumentError(
        "image_basis: rtol must be finite and non-negative, got $rtol"))
    return val
end

function _image_basis_scaled(::Type{T}, A::Matrix{T}, tol_rel::T) where {T <:
                                                                         Union{Float32,
        Float64}}
    m = size(A, 1)
    F = svd!(A)
    isempty(F.S) && return Matrix{T}(undef, m, 0)
    s1 = F.S[1]
    iszero(s1) && return Matrix{T}(undef, m, 0)
    thresh = tol_rel * s1
    r = count(σ -> σ > thresh, F.S)
    return Matrix{T}(F.U[:, 1:r])
end

function _image_basis_scaled(::Type{T}, A::Matrix{T}, tol_rel::T) where {T <: AbstractFloat}
    m, n = size(A)
    kmax = min(m, n)
    Q = Matrix{T}(undef, m, kmax)
    r = 0
    σ1 = zero(T)
    for k in 1:kmax
        piv = k
        max_norm = zero(T)
        for j in k:n
            nj = norm(view(A, :, j))
            if nj > max_norm
                max_norm = nj
                piv = j
            end
        end
        if k == 1
            σ1 = max_norm
        end
        (iszero(max_norm) || max_norm ≤ tol_rel * σ1) && break
        if piv != k
            for i in 1:m
                A[i, k], A[i, piv] = A[i, piv], A[i, k]
            end
        end
        q = Vector{T}(undef, m)
        inv_norm = inv(max_norm)
        for i in 1:m
            q[i] = A[i, k] * inv_norm
        end
        # Two-pass Modified Gram-Schmidt re-orthogonalization against existing basis columns.
        for _ in 1:2
            for j in 1:r
                qj = view(Q, :, j)
                c = dot(qj, q)
                axpy!(-c, qj, q)
            end
        end
        nq = norm(q)
        nq ≤ tol_rel && break
        inv_nq = inv(nq)
        for i in 1:m
            Q[i, r + 1] = q[i] * inv_nq
        end
        r += 1
        qnew = view(Q, :, r)
        for j in (k + 1):n
            aj = view(A, :, j)
            for _ in 1:2
                c = dot(qnew, aj)
                axpy!(-c, qnew, aj)
            end
        end
    end
    return Q[:, 1:r]
end

"""
    image_basis(M::AbstractMatrix; rtol = nothing) -> Matrix{T}

Return an orthonormal `Matrix{T}` whose columns span the image (column space) `im(M)` in the native
floating-point type `T` of `M`, without mutating `M` or upcasting `T`.

Scales `M` internally by an exact power of two so extreme magnitudes do not overflow or underflow.
Uses `svd!` for `Float32`/`Float64` and two-pass column-pivoted Modified Gram–Schmidt for generic
floating-point types such as `BigFloat`. Returns an `size(M, 1) × 0` matrix for zero or empty
matrices.

Throws `ArgumentError` on non-1-based indexing, `Bool`/non-real or non-finite entries, or invalid
`rtol`.
"""
function image_basis(M::AbstractMatrix; rtol = nothing)
    Base.require_one_based_indexing(M)
    T = _image_basis_eltype(M)
    T <: AbstractFloat || throw(ArgumentError(
        "image_basis: M must contain real numeric entries, got element type $T"))
    T === Float16 && throw(ArgumentError("image_basis: Float16 matrices are not supported"))
    m, n = size(M)
    tol_rel = _image_basis_rtol(T, rtol, max(m, n))
    A = _copy_finite_real_matrix(T, "image_basis", "M", M)
    (m == 0 || n == 0) && return Matrix{T}(undef, m, 0)
    if iszero(tol_rel)
        # Exact column-space mode (rtol == 0): per-column power-of-two rescaling preserves
        # im(M) without underflowing small columns paired with much larger ones.
        any_nonzero = false
        for j in 1:n
            col_max = zero(T)
            for i in 1:m
                ax = abs(A[i, j])
                if ax > col_max
                    col_max = ax
                end
            end
            iszero(col_max) && continue
            any_nonzero = true
            exp_shift = -exponent(col_max)
            for i in 1:m
                A[i, j] = ldexp(A[i, j], exp_shift)
            end
        end
        any_nonzero || return Matrix{T}(undef, m, 0)
    else
        maxabs = zero(T)
        for x in A
            ax = abs(x)
            if ax > maxabs
                maxabs = ax
            end
        end
        iszero(maxabs) && return Matrix{T}(undef, m, 0)
        # Uniform power-of-two rescaling preserves im(M) and relative singular values.
        exp_shift = -exponent(maxabs)
        for idx in eachindex(A)
            A[idx] = ldexp(A[idx], exp_shift)
        end
    end
    return _image_basis_scaled(T, A, tol_rel)
end

# ---- Covariant Legendre transform & Lagrangian -> Multisymplectic converter --

_default_density_dim(density) = hasproperty(density, :D) ? Int(density.D) : 1
_density_param_defaults(density::LagrangianDensity) = density.params
function _density_param_defaults(density)
    hasproperty(density, :params) && return density.params
    return nothing
end

function _symbolic_lagrangian(density::LagrangianDensity, D::Integer,
        u_vars, v_vars, w_vars, psyms, p_names::Tuple = Tuple(keys(density.params)))
    return sum(d -> density.L(u_vars[d], v_vars[d], w_vars[d], psyms...), 1:D)
end

function _symbolic_lagrangian(density, D::Integer, u_vars, v_vars, w_vars, psyms,
        p_names::Tuple = let d = _density_param_defaults(density)
            d isa NamedTuple ? Tuple(keys(d)) : ()
        end)
    p_nt = NamedTuple{p_names}(Tuple(psyms))
    u_arg = D == 1 ? u_vars[1] : u_vars
    v_arg = D == 1 ? v_vars[1] : v_vars
    w_arg = D == 1 ? w_vars[1] : w_vars
    try
        return density(u_arg, v_arg, w_arg, p_nt)
    catch e
        if D == 1
            try
                return density(u_vars, v_vars, w_vars, p_nt)
            catch
                throw(ArgumentError(
                    "covariant Legendre transform: cannot symbolically evaluate density $(typeof(density)) at D = $D ($e)"))
            end
        end
        throw(ArgumentError(
            "covariant Legendre transform: cannot symbolically evaluate density $(typeof(density)) at D = $D ($e)"))
    end
end

function _infer_param_float_type(params)
    params isa NamedTuple || return Float64
    Tacc = Union{}
    for v in values(params)
        if v isa AbstractFloat
            Tacc = promote_type(Tacc, typeof(v))
        elseif v isa Tuple
            for x in v
                x isa AbstractFloat && (Tacc = promote_type(Tacc, typeof(x)))
            end
        end
    end
    return Tacc === Union{} ? Float64 : Tacc
end

function _canonical_structure_matrices(::Type{T}, D::Int) where {T <: AbstractFloat}
    n = 3 * D
    K = zeros(T, n, n)
    L = zeros(T, n, n)
    for d in 1:D
        K[d, D + d] = -one(T)
        K[D + d, d] = one(T)
        L[d, 2D + d] = -one(T)
        L[2D + d, d] = one(T)
    end
    return K, L
end

function _symbolic_pivot_rank(expr, u_set)
    vars = Symbolics.get_variables(expr)
    isempty(vars) && return 2
    any(v -> Symbolics.unwrap(v) in u_set, vars) && return 0
    return 1
end

function _symbolic_linear_solve_no_upcast(M::AbstractMatrix, rhs::AbstractVector,
        u_vars = ())
    m = size(M, 1)
    # Fast path for diagonal (v, w) Hessians, preserving raw symbolic terms without Float64 upcast.
    is_diag = true
    for j in 1:m, i in 1:m

        i == j && continue
        if !_is_sym_zero(M[i, j])
            is_diag = false
            break
        end
    end
    if is_diag
        sol = Vector{Any}(undef, m)
        for i in 1:m
            _is_sym_zero(M[i, i]) && return nothing
            sol[i] = rhs[i] / M[i, i]
        end
        return sol
    end

    # General Gaussian elimination using simplify only for zero tests (never replacing expressions).
    # Prefer numeric, then u-independent, pivots to avoid artificial divisions by state variables.
    u_set = Set(Symbolics.unwrap(uv) for uv in u_vars)
    A = Any[M[i, j] for i in 1:m, j in 1:m]
    b = Any[rhs[i] for i in 1:m]
    for k in 1:m
        piv = 0
        best_rank = -1
        for i in k:m
            if !_is_sym_zero(A[i, k])
                rk = _symbolic_pivot_rank(A[i, k], u_set)
                if rk > best_rank
                    best_rank = rk
                    piv = i
                    rk == 2 && break
                end
            end
        end
        piv == 0 && return nothing
        if piv != k
            for j in k:m
                A[k, j], A[piv, j] = A[piv, j], A[k, j]
            end
            b[k], b[piv] = b[piv], b[k]
        end
        akk = A[k, k]
        for i in (k + 1):m
            _is_sym_zero(A[i, k]) && continue
            factor = A[i, k] / akk
            A[i, k] = zero(akk)
            for j in (k + 1):m
                A[i, j] = A[i, j] - factor * A[k, j]
            end
            b[i] = b[i] - factor * b[k]
        end
    end
    x = Vector{Any}(undef, m)
    for i in m:-1:1
        s = b[i]
        for j in (i + 1):m
            _is_sym_zero(A[i, j]) && continue
            s = s - A[i, j] * x[j]
        end
        x[i] = s / A[i, i]
    end
    return x
end

function _check_numeric_hessian_invertible(
        ::Type{T}, H_vw::AbstractMatrix, u_vars, psyms, p_vals_tuple) where {
        T <: AbstractFloat}
    m = size(H_vw, 1)
    D = length(u_vars)
    H_fn_oop, _ = Symbolics.build_function(H_vw, u_vars, psyms...; expression = Val(false))
    u_zero = zeros(T, D)
    H_num_raw = H_fn_oop(u_zero, p_vals_tuple...)
    H_num = Matrix{T}(undef, m, m)
    for j in 1:m, i in 1:m

        val = convert(T, H_num_raw[i, j])
        isfinite(val) || throw(ArgumentError(
            "covariant Legendre transform: (v, w) Hessian is not finite at u = 0 and the given parameters"))
        H_num[i, j] = val
    end
    Q = image_basis(H_num)
    size(Q, 2) == m || throw(ArgumentError(
        "covariant Legendre transform: (v, w) Hessian is numerically singular at u = 0 and the given parameters"))
    return nothing
end

"""
    covariant_legendre_transform(density, D = _default_density_dim(density);
                                 params = _density_param_defaults(density), T = nothing)

Apply the covariant Legendre transform to a Lagrangian density `L(u, v, w)` of `D` components,
producing the canonical first-order multisymplectic representation in block-ordered state
`z = (u₁, …, u_D, p₁, …, p_D, π₁, …, π_D)` (`n = 3D`) with

```math
p = \\frac{\\partial L}{\\partial v}, \\qquad \\pi = \\frac{\\partial L}{\\partial w}, \\qquad
S(z) = p \\cdot v + \\pi \\cdot w - L(u, v(z), w(z)),
```

and skew-symmetric structure matrices

```math
K = \\begin{pmatrix} 0 & -I_D & 0 \\\\ I_D & 0 & 0 \\\\ 0 & 0 & 0 \\end{pmatrix}, \\qquad
L = \\begin{pmatrix} 0 & 0 & -I_D \\\\ 0 & 0 & 0 \\\\ I_D & 0 & 0 \\end{pmatrix}.
```

Returns `(; K, L, hamiltonian, D, state_dim)`, with default parameters on `hamiltonian` converted
to the target element type `T`. Throws `ArgumentError` naming `"Legendre transform"` if
`(∂L/∂v, ∂L/∂w)` is not affine in `(v, w)`, if the `(2D) × (2D)` `(v, w)` Hessian is symbolically
singular or numerically singular/non-finite at `u = 0` and `params`, or if `params` or `T` is
invalid.
"""
function covariant_legendre_transform(density, D::Integer = _default_density_dim(density);
        params = _density_param_defaults(density), T = nothing)
    D isa Bool && throw(ArgumentError(
        "covariant Legendre transform: D must not be Bool"))
    (D ≥ 1 && D ≤ typemax(Int)) || throw(ArgumentError(
        "covariant Legendre transform: D must be ≥ 1, got $D"))
    D_int = Int(D)

    p_defaults = _density_param_defaults(density)
    has_defaults = p_defaults isa NamedTuple
    if params === nothing && !has_defaults
        p_all = NamedTuple()
    else
        _, p_all = _normalize_hamiltonian_params("covariant Legendre transform", params)
    end
    if has_defaults
        p_names = Tuple(keys(p_defaults))
        for nm in p_names
            haskey(p_all, nm) || throw(ArgumentError(
                "covariant Legendre transform: missing parameter :$nm"))
        end
    else
        p_names = Tuple(keys(p_all))
    end
    p_used = NamedTuple{p_names}(p_all)
    _check_real_params("covariant Legendre transform", values(p_used))
    for v in values(p_used)
        v isa Dual && throw(ArgumentError(
            "covariant Legendre transform: parameter values must not be Dual, got $(typeof(v))"))
    end

    T_mat = T === nothing ? _infer_param_float_type(p_used) : T
    (T_mat isa Type && T_mat <: AbstractFloat) || throw(ArgumentError(
        "covariant Legendre transform: element type must be a float, got $T_mat"))
    isconcretetype(T_mat) || throw(ArgumentError(
        "covariant Legendre transform: element type must be concrete, got $T_mat"))
    T_mat === Float16 && throw(ArgumentError(
        "covariant Legendre transform: Float16 is not supported"))

    u_vars = [Symbolics.variable(:u, d) for d in 1:D_int]
    v_vars = [Symbolics.variable(:v, d) for d in 1:D_int]
    w_vars = [Symbolics.variable(:w, d) for d in 1:D_int]
    p_vars = [Symbolics.variable(:p, d) for d in 1:D_int]
    π_vars = [Symbolics.variable(:π, d) for d in 1:D_int]
    psyms = [Symbolics.variable(nm) for nm in p_names]

    L_expr = _symbolic_lagrangian(density, D_int, u_vars, v_vars, w_vars, psyms, p_names)
    q_vars = vcat(v_vars, w_vars)
    η_vars = vcat(p_vars, π_vars)
    m = 2 * D_int

    grad_q = [Symbolics.derivative(L_expr, qk) for qk in q_vars]
    H_vw = Symbolics.jacobian(grad_q, q_vars)

    # Check affinity in (v, w): every entry of H_vw must be independent of (v, w).
    for h in H_vw, qk in q_vars

        _is_sym_zero(Symbolics.derivative(h, qk)) || throw(ArgumentError(
            "covariant Legendre transform: ∂L/∂(v, w) is not affine in (v, w)"))
    end

    zero_sub = Dict(qk => 0 for qk in q_vars)
    b_vec = [Symbolics.substitute(grad_q[i], zero_sub) for i in 1:m]
    rhs = [_is_sym_zero(b_vec[i]) ? η_vars[i] : η_vars[i] - b_vec[i] for i in 1:m]

    q_sol = _symbolic_linear_solve_no_upcast(H_vw, rhs, u_vars)
    q_sol === nothing && throw(ArgumentError(
        "covariant Legendre transform: (v, w) Hessian is symbolically singular"))

    p_vals_tuple = map(values(p_used)) do v
        vt = convert(T_mat, v)
        isfinite(vt) || throw(ArgumentError(
            "covariant Legendre transform: parameter values must be finite in $T_mat, got $v"))
        vt
    end
    p_typed = NamedTuple{p_names}(p_vals_tuple)
    _check_numeric_hessian_invertible(T_mat, H_vw, u_vars, psyms, p_vals_tuple)

    sub_dict = Dict(q_vars[i] => q_sol[i] for i in 1:m)
    L_sub = Symbolics.substitute(L_expr, sub_dict)
    pv_pw = sum(i -> η_vars[i] * q_sol[i], 1:m)
    S_expr = pv_pw - L_sub

    z_vars = vcat(u_vars, p_vars, π_vars)
    H_ms = MultisymplecticHamiltonian(S_expr, z_vars; params = p_typed)
    K_mat, L_mat = _canonical_structure_matrices(T_mat, D_int)
    return (K = K_mat, L = L_mat, hamiltonian = H_ms, D = D_int, state_dim = 3 * D_int)
end

function _lagrangian_momenta(
        density::LagrangianDensity, u, v, w, params, ::Val{D}) where {D}
    p = ntuple(d -> derivative_v(density, u[d], v[d], w[d], params), Val(D))
    πv = ntuple(d -> derivative_w(density, u[d], v[d], w[d], params), Val(D))
    return p, πv
end

function _lagrangian_momenta(density, u, v, w, params, ::Val{D}) where {D}
    u_t = ntuple(d -> u[d], Val(D))
    v_t = ntuple(d -> v[d], Val(D))
    w_t = ntuple(d -> w[d], Val(D))
    derivs = derivatives(density, u_t, v_t, w_t, params)
    return derivs.v, derivs.w
end

@inline function _ms_point_parameters(params::NamedTuple{K}, x) where {K}
    if :x in K
        Tx = promote_type(typeof(getfield(params, :x)), typeof(x))
        return merge(params, (; x = convert(Tx, x)))
    end
    return params
end
@inline _ms_point_parameters(params, x) = params

function _check_real_finite_scalar(
        ::Type{T}, fn::AbstractString, label::AbstractString, x) where {T}
    x isa Bool && throw(ArgumentError("$fn: $label must not be Bool"))
    (x isa Real && !(x isa Dual)) || throw(ArgumentError(
        "$fn: $label must be a real number, got $(typeof(x))"))
    xT = convert(T, x)
    isfinite(xT) || throw(ArgumentError("$fn: $label must be finite in $T, got $x"))
    return xT
end

function _check_real_finite_params(::Type{T}, fn::AbstractString, params) where {T}
    for (k, val) in pairs(params)
        if val isa Tuple || val isa AbstractVector
            for x in val
                _check_real_finite_scalar(T, fn, "parameter :$k", x)
            end
        else
            _check_real_finite_scalar(T, fn, "parameter :$k", val)
        end
    end
    return nothing
end

@inline _promoted_entry_type(::Tuple{}) = Union{}
@inline function _promoted_entry_type(t::Tuple)
    return promote_type(typeof(first(t)), _promoted_entry_type(Base.tail(t)))
end
@inline function _promoted_entry_type(v::AbstractArray{E}) where {E}
    isconcretetype(E) && return E
    T = Union{}
    for x in v
        T = promote_type(T, typeof(x))
    end
    return T
end
@inline function _promoted_entry_type(v)
    T = Union{}
    for x in v
        T = promote_type(T, typeof(x))
    end
    return T
end

function _map_uvw_point(::Type{T}, density, u, v, w, params, ::Val{D}) where {T, D}
    p, πv = _lagrangian_momenta(density, u, v, w, params, Val(D))
    RT = promote_type(T, _promoted_entry_type(u), _promoted_entry_type(v),
        _promoted_entry_type(w), _promoted_entry_type(p), _promoted_entry_type(πv))
    z = Vector{RT}(undef, 3 * D)
    for d in 1:D
        z[d] = convert(RT, u[d])
        z[D + d] = convert(RT, p[d])
        z[2 * D + d] = convert(RT, πv[d])
    end
    return z
end

"""
    multisymplectic_problem(prob::LagrangianPDEProblem; bc = :dirichlet)

Convert a [`LagrangianPDEProblem`](@ref) to an equivalent [`MultisymplecticPDEProblem`](@ref) via
[`covariant_legendre_transform`](@ref), mapping `(u, v, w) ↦ z = (u, ∂L/∂v, ∂L/∂w)` for initial
data, boundary data (when `bc === :dirichlet`), exact solutions, and forcing without silent upcast.

Throws `ArgumentError` naming `"Legendre transform"` if the problem's density is singular or
non-affine in `(v, w)`.
"""
function multisymplectic_problem(prob::LagrangianPDEProblem{T}; bc = :dirichlet) where {T}
    (bc === :periodic || bc === :dirichlet) || throw(ArgumentError(
        "multisymplectic_problem: bc must be :periodic or :dirichlet, got $bc"))
    D = prob.D
    val_D = Val(D)
    lt = covariant_legendre_transform(prob.density, D; params = prob.params, T = T)
    dens = prob.density
    lag_ics = prob.ics_function

    ics_fn = function (x, p)
        raw = lag_ics(x, p)
        nx = length(x)
        Z = Matrix{T}(undef, nx, 3 * D)
        for j in 1:nx
            pj = _ms_point_parameters(p, x[j])
            uj = ntuple(d -> raw.u[j, d], val_D)
            vj = ntuple(d -> raw.v[j, d], val_D)
            wj = ntuple(d -> raw.w[j, d], val_D)
            pj_mom, πj_mom = _lagrangian_momenta(dens, uj, vj, wj, pj, val_D)
            for d in 1:D
                Z[j, d] = convert(T, uj[d])
                Z[j, D + d] = convert(T, pj_mom[d])
                Z[j, 2 * D + d] = convert(T, πj_mom[d])
            end
        end
        return Z
    end

    bcs_fn = if bc === :dirichlet
        lag_bcs = prob.bcs_function
        xa, xb = prob.xspan
        function (t, p)
            sides = lag_bcs(t, p)
            zl = _map_uvw_point(T, dens, sides.left.u, sides.left.v, sides.left.w,
                _ms_point_parameters(p, xa), val_D)
            zr = _map_uvw_point(T, dens, sides.right.u, sides.right.v, sides.right.w,
                _ms_point_parameters(p, xb), val_D)
            return (left = zl, right = zr)
        end
    else
        nothing
    end

    sol_fn = if prob.solutions === nothing
        nothing
    else
        su, sv, sw = prob.solutions.u, prob.solutions.v, prob.solutions.w
        function (t, x, p)
            if x isa AbstractVector
                nx = length(x)
                u_all = su(t, x, p)
                v_all = sv(t, x, p)
                w_all = sw(t, x, p)
                RT_base = promote_type(T, _promoted_entry_type(u_all),
                    _promoted_entry_type(v_all), _promoted_entry_type(w_all))
                nx == 0 && return Vector{RT_base}(undef, 0)
                RT = Union{}
                out = Vector{RT_base}(undef, 0)
                for j in 1:nx
                    pj = _ms_point_parameters(p, x[j])
                    uj = ntuple(d -> u_all[(d - 1) * nx + j], val_D)
                    vj = ntuple(d -> v_all[(d - 1) * nx + j], val_D)
                    wj = ntuple(d -> w_all[(d - 1) * nx + j], val_D)
                    pm, πm = _lagrangian_momenta(dens, uj, vj, wj, pj, val_D)
                    RT_j = promote_type(
                        RT_base, _promoted_entry_type(pm), _promoted_entry_type(πm))
                    if j == 1
                        RT = RT_j
                        out = Vector{RT}(undef, 3 * D * nx)
                    elseif promote_type(RT, RT_j) !== RT
                        RT = promote_type(RT, RT_j)
                        out = convert(Vector{RT}, out)
                    end
                    for d in 1:D
                        out[(d - 1) * nx + j] = convert(RT, uj[d])
                        out[(D + d - 1) * nx + j] = convert(RT, pm[d])
                        out[(2 * D + d - 1) * nx + j] = convert(RT, πm[d])
                    end
                end
                return out
            end
            u_pt = su(t, x, p)
            v_pt = sv(t, x, p)
            w_pt = sw(t, x, p)
            return _map_uvw_point(
                T, dens, u_pt, v_pt, w_pt, _ms_point_parameters(p, x), val_D)
        end
    end

    # In LagrangianPDEProblem, forcing enters ∂_t(∂L/∂v) + ∂_x(∂L/∂w) - ∂L/∂u = f,
    # i.e. -p_t - π_x = -∂L/∂u - f = ∂S/∂u - f, so f_ms = (-f, 0, 0).
    forcing_fn = if prob.forcing === nothing
        nothing
    else
        lag_f = prob.forcing
        function (t, x, p)
            fv = lag_f(t, x, p)
            out = zeros(T, 3 * D)
            for d in 1:D
                out[d] = -convert(T, _field_component(fv, d))
            end
            return out
        end
    end

    return MultisymplecticPDEProblem(lt.K, lt.L, lt.hamiltonian;
        D = D,
        bc = bc,
        ics_function = ics_fn,
        bcs_function = bcs_fn,
        solutions = sol_fn,
        timespan = prob.timespan,
        timestep = prob.timestep,
        xspan = prob.xspan,
        xstep = prob.xstep,
        params = prob.params === nothing ? NamedTuple() : prob.params,
        forcing = forcing_fn)
end
