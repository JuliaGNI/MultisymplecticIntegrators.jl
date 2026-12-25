"""
    LeafState

What the checks of a [`LeafMethod`](@ref) read of the family at one `θ`, by [`leaf_state`](@ref).
`N` is the number of parameters.

  - `finite`: whether the density, its derivatives, the momentum and the sums over them are finite
    on the nodes and the midpoints. Where it is `false`, every other field is `NaN`.
  - `resolution`: the largest difference of the rule on the nodes and the rule on the midpoints,
    over the momentum and the derivatives of the mass, each relative to its scale.
  - `form_error`: the spectral norm of the difference of the scaled form of the two rules.
  - `leaf`: the largest derivative of the mass on the nodes, relative to its scale.
  - `rank`: the smallest singular value of the matrix of the unit tangent vectors. It is zero where
    a direction in the parameters does not change the density.
  - `rates`: `‖∂_i u‖ / ‖u‖`, the inverse of the scale of each parameter, or zero where `u` is zero.
  - `form`: the smallest singular value of the scaled form.
  - `angle`: the smallest singular value of the form in an orthonormal basis of the tangent
    vectors, which does not depend on the coordinates `θ`.
  - `ω`: the form itself.
"""
struct LeafState{N, T, NN}
    finite::Bool
    resolution::T
    form_error::T
    leaf::T
    rank::T
    rates::SVector{N, T}
    form::T
    angle::T
    ω::SMatrix{N, N, T, NN}
end

function LeafState{N, T, NN}() where {N, T, NN}
    z = T(NaN)
    return LeafState{N, T, NN}(false, z, z, z, z, fill(z, SVector{N, T}), z, z,
        fill(z, SMatrix{N, N, T, NN}))
end

"""
    leaf_state(P::LeafSystem, θ) -> LeafState

The state of a family at `θ` for the checks of a [`LeafMethod`](@ref).

The tangent vector of a parameter is `t_i = (√(ℓ/2) ∂_i u, (∂_i U − ⟨∂_i U⟩)/√(2ℓ))` with the length
`ℓ = min(‖u‖/‖uₓ‖, L)`, and the scaled form is `ω_ij / (|t_i| |t_j|)`. It does not depend on the
units of `x`, `u` and `θ`. The norms take the nodes and the midpoints together.
"""
function leaf_state(P::LeafSystem{<:Any, <:Any, <:Any, T}, θ::SVector{N, T}) where {N, T}
    (; ansatz, a, L, n) = P
    x = [a + r * (L / 2n) for r in 0:(2n - 1)]
    u = T[density(ansatz, θ, y) for y in x]
    uₓ = T[leaf_slope(ansatz, θ, y) for y in x]
    ∂u, ∂U = Matrix{T}(undef, 2n, N), Matrix{T}(undef, 2n, N)
    for (r, y) in enumerate(x)
        ∂u[r, :] = ForwardDiff.gradient(t -> density(ansatz, t, y), θ)
        ∂U[r, :] = ForwardDiff.gradient(V -> variation(ansatz, θ, V, y), zero(θ))
    end
    ∂U .-= sum(∂U; dims = 1) ./ 2n
    # 1 for the norm of a direction that changes nothing
    scale(c) = c > 0 ? c : one(T)
    w = sqrt(L / 2n)
    norms = [w * norm(view(∂u, :, i)) for i in 1:N]
    ratio = norm(u) / norm(uₓ)
    ℓ = ratio < L ? ratio : L                    # L for a constant and for a zero density
    t = w .* vcat(sqrt(ℓ / 2) .* ∂u, ∂U ./ sqrt(2ℓ))
    c = [scale(norm(view(t, :, i))) for i in 1:N]
    u_norm = w * norm(u)
    function rule(r)
        p, q = ∂u[r, :], ∂U[r, :]
        W = transpose(p) * q .* (L / n)
        ω = (W .- transpose(W)) ./ 2
        defect = vec(sum(p; dims = 1)) .* (L / n) ./ (sqrt(L) .* scale.(norms))
        J = sum(v -> v^2 / 2, view(u, r)) * (L / n)
        return (; norm = norm(view(u, r)), momentum = J, defect, ω,
            scaled = ω ./ (c .* transpose(c)))
    end
    A, B = rule(1:2:2n), rule(2:2:2n)
    # a derivative that is not finite makes the form of its rule so
    all(M -> all(isfinite, M), (u, uₓ, A.scaled, B.scaled)) &&
    isfinite(A.momentum) && isfinite(B.momentum) ||
        return LeafState{N, T, N * N}()
    # |J₁ − J₂| / max(J₁, J₂) from the norms, avoiding cancellation in squares
    low, high = minmax(A.norm, B.norm)
    momentum = high > 0 ? (high - low) / high * (1 + low / high) : zero(T)
    unit = t ./ transpose(c)
    Q = Matrix(qr(unit).Q)
    K = transpose(view(Q, 1:2n, :)) * view(Q, (2n + 1):4n, :)
    return LeafState{N, T, N * N}(true,
        max(momentum, maximum(abs, A.defect .- B.defect)), opnorm(A.scaled .- B.scaled),
        maximum(abs, A.defect), last(svdvals(unit)),
        SVector{N, T}(ntuple(i -> u_norm > 0 ? norms[i] / u_norm : zero(T), Val(N))),
        last(svdvals(A.scaled)), last(svdvals(K .- transpose(K))), SMatrix{N, N, T}(A.ω))
end

function leaf_causes(s::LeafState)
    return "Either the family is degenerate at this density (atoms that coincide, parameters " *
           "without a conjugate partner), or its coordinates are (a chart that ends here, " *
           "directions that are almost parallel). The angle, which does not depend on the " *
           "coordinates, is $(s.angle)."
end

const LEAF_NOT_FINITE = "the density or its derivatives are not finite: an atom has no positive " *
                        "width, a step is too long, or the numbers overflow."

"""
    leaf_reason(s::LeafState, n, ω = s.ω) -> Union{String, Nothing}

The reason why a run on `n` nodes stops at the state `s`, or `nothing`. `ω` is the form at the state
before `s`.

The checks run in this order: the numbers are finite, the nodes resolve the density, the family
stays in the leaf, the form is regular, and no singular form lies between `ω` and that of `s`. The
resolution comes before the leaf, because too few nodes also give a mass that changes. The bound of
each is `√eps(T)`, and a `NaN` stops the run.
"""
function leaf_reason(s::LeafState{N, T}, n, ω = s.ω) where {N, T}
    tol = sqrt(eps(T))
    s.finite || return LEAF_NOT_FINITE
    in_leaf = s.leaf <= tol
    e = in_leaf ? max(s.resolution, s.form_error) : s.resolution
    e <= tol ||
        return "$n nodes do not resolve the density: the rule on the nodes and the " *
               "rule on the midpoints differ by $e, bound $tol. Use more nodes. If this does not " *
               "help, the density is not periodic: too few images of an atom, or an atom near the " *
               "end of the interval."
    in_leaf ||
        return "the total mass changes with a parameter ($(s.leaf), bound $tol), so the " *
               "family is in no leaf: a free mass, or too few images of a periodic sum."
    s.form >= tol ||
        return "the form is singular (smallest singular value $(s.form), bound " *
               "$tol). " * leaf_causes(s)
    k = leaf_crossings(ω, s.ω)
    k == 0 ||
        return "the step crosses $k singular form$(k > 1 ? "s" : ""). " * leaf_causes(s)
    return nothing
end

"""
    leaf_crossings(ω₀, ω₁)

The number of singular forms on the segment from `ω₀` to `ω₁`, two regular antisymmetric matrices:
`(1 − s) ω₀ + s ω₁` is singular where `ω₀⁻¹ ω₁` has the eigenvalue `−(1 − s)/s`, a negative real
number. The eigenvalues come in pairs, so the number is half of theirs. Round-off splits a pair into
two complex numbers, so an eigenvalue `μ` counts as real where `|Im μ| ≤ eps^(1/4) |μ|`.
"""
function leaf_crossings(ω₀::SMatrix{N, N, T}, ω₁::SMatrix{N, N, T}) where {N, T}
    tol = sqrt(sqrt(eps(T)))
    μ = eigvals(Matrix(ω₀) \ Matrix(ω₁))
    return count(m -> real(m) < 0 && abs(imag(m)) <= tol * abs(m), μ) ÷ 2
end

"""
    check_leaf_start(P::LeafSystem, problem::ScalarLawProblem, θ)

The checks of a [`LeafMethod`](@ref) before the first step, at the initial parameters `θ`. The
first that fails throws an `ArgumentError` with its reason. It returns the form at `θ`.
"""
function check_leaf_start(P::LeafSystem, problem::ScalarLawProblem{T}, θ::SVector{
        N, T}) where {
        N, T}
    refuse(text) = throw(ArgumentError("LeafMethod: " * text))
    (T === Float32 || T === Float64) ||
        refuse("a run needs Float32 or Float64, got a problem in $T")
    # the constructor of the problem has evaluated h at the same point
    for (name, y) in (
        ("the density of the family", density(P.ansatz, θ, P.a)),
        ("the variation of the family", variation(P.ansatz, θ, ones(SVector{N, T}), P.a)),
        ("the density of the Hamiltonian", P.h(first(problem.ics), zero(T), P.a, P.params)))
        promote_type(T, typeof(y)) === T ||
            refuse("$name returns $(typeof(y)) in a run in $T: store its numbers in $T")
    end
    tol = sqrt(eps(T))
    s = leaf_state(P, θ)
    s.finite || refuse("at the initial parameters $θ, " * LEAF_NOT_FINITE)
    # the run ends at its last step, which can lie before the end of the time span
    first_time, duration = first(timespan(problem)), ntime(problem) * timestep(problem)
    shock = shock_time(problem, duration)
    shock == T(Inf) ||
        refuse("the solution forms a shock at t = $(first_time + shock), and the " *
               "run ends at $(first_time + duration). After the shock the solution is not " *
               "smooth, and the form does not select the entropy solution. End the run before it.")
    is_gauge(P, θ, s) &&
        refuse("a direction in the parameters does not change the density (a " *
               "gauge direction), which the method does not support: remove one parameter.")
    e = pair_error(P, θ)
    e <= tol ||
        refuse("`density` and `variation` contradict each other: ∂_V u and ∂ₓ ∂_V U " *
               "differ by $e, bound $tol.")
    why = leaf_reason(s, P.n)
    why === nothing || refuse("at the start, " * why)
    own, data = leaf_sum(y -> density(P.ansatz, θ, y), P), mass(problem)
    abs(own - data) <= tol * data_integral(abs, problem) || refuse(
        "the mass of the family is $own and that of the initial data is $data. The mass is " *
        "constant in the run, so the family cannot approach the data.")
    energy, force = leaf_energy(P, θ), leaf_force(P, θ)
    isfinite(energy) && all(isfinite, force) && all(isfinite, s.ω \ force) ||
        refuse("at the initial parameters $θ, the Hamiltonian or its gradient is not finite.")
    return s.ω
end

# The largest relative difference of ∂_i u and ∂ₓ ∂_i U on the nodes, over the parameters.
function pair_error(P::LeafSystem, θ::SVector{N, T}) where {N, T}
    x = [P.a + r * (P.L / P.n) for r in 0:(P.n - 1)]
    p = [ForwardDiff.gradient(t -> density(P.ansatz, t, y), θ) for y in x]
    q = [ForwardDiff.derivative(
             z -> ForwardDiff.gradient(V -> variation(P.ansatz, θ, V, z), zero(θ)), y)
         for y in x]
    worst = zero(T)
    for i in 1:N
        size_i = max(norm(v[i] for v in p), norm(v[i] for v in q))
        iszero(size_i) || (worst = max(worst, norm(v[i] for v in p - q) / size_i))
    end
    return worst
end

# Whether a combination of the tangent vectors vanishes at θ, whose state is `s`, and at a second
# state near it. Two atoms that coincide have such a combination at θ alone. The second state moves
# each parameter by up to 2 % of its scale, each by another amount; a parameter that changes nothing
# at θ, or at a zero density, has the scale 1.
function is_gauge(P::LeafSystem, θ::SVector{N, T}, s::LeafState{N, T}) where {N, T}
    tol = sqrt(eps(T)) * sqrt(sqrt(eps(T)))
    s.rank < tol || return false
    shift = ntuple(Val(N)) do i
        r = s.rates[i]
        scale = isfinite(r) && r > 0 && isfinite(inv(r)) ? inv(r) : one(T)
        T(i) / (50 * N) * scale
    end
    return leaf_state(P, θ + SVector{N, T}(shift)).rank < tol
end

"""
    shock_time(problem::ScalarLawProblem{T}, t; limit = 100_000) -> T

The time from the start at which `u_t + ∂ₓ h_u(u, x) = 0` forms a shock, or `Inf` where that is
after `t`. It is also `Inf` for an `h` that depends on `uₓ`, which has no characteristics, and for
an `h` whose third derivative in `u` is zero at every point of the data, which counts as a linear
transport, whose characteristics never meet.

The characteristics `ẋ = h_uu`, `u̇ = −h_ux` start at 2048 uniform points, or at as many as the
output grid has where these are more, with the slope of the data by differences of fourth order.
Each carries its derivative `X = ∂x/∂ξ` in the starting point `ξ`, and the shock is the first zero
of `X`. `h` is taken at the point of the period, so a formula on `xspan` is enough.

  - Where `h_ux(v, y)` is zero for every value `v` of the data at the starting points and every `y`
    of 2049 uniform points over the period, `u` stays constant on each characteristic, and the time
    is `1/max(−h_uuu ∂ₓu₀)`, or `Inf` where that maximum is not positive. A dependence of `h` on `x`
    that is narrower than 1/2048 of the period can be missed.
  - Otherwise all characteristics take the same steps, each two half steps of the classical
    Runge–Kutta method. A step is halved until `X` differs from that of one whole step by at most
    `√eps(T) (1 + |X|)` and no characteristic moves by more than 1/16 of the period, at its speed at
    the start of the step. It is doubled after a difference of at most `√eps(T)/64`. A step in which
    `X` has a zero is halved until it is at most 1/1000 of the elapsed time, and linear
    interpolation gives the zero.

It throws an `ArgumentError` where the derivatives of `h` are not finite on the data, where a
characteristic cannot be followed, because `h` or a derivative is not finite there or changes too
fast, and where `limit` trial steps do not reach the shock or `t`. A run that reaches the limit can
take minutes before this refusal.

The shock is sought on the starting points only, so the time is late for data that these points
hardly resolve: for `u³/6` and a Gaussian pulse `exp(−(x/w)²)` by 1e-3 of the time at `w = 0.01` of
the period, and by 7e-3 at `w = 0.003`. In `Float32` an `h` with more than about 16 waves in the
period is not sure to be resolved, because a step can pass a whole wave, and the slope of small
waves on a mean value carries the round-off of the data: `1 + 5e-4 sin(2πx)` gives the time to about
2 %.
"""
function shock_time(problem::ScalarLawProblem{T}, t::T; limit = 100_000) where {T}
    refuse(text) = throw(ArgumentError("LeafMethod: " * text))
    h, params = hamiltonian(problem), parameters(problem)
    D = ForwardDiff.derivative
    hᵤ(u, x) = D(v -> h(v, zero(v), x, params), u)
    hᵤᵤ(u, x) = D(v -> hᵤ(v, x), u)
    hᵤₓ(u, x) = D(y -> hᵤ(u, y), x)
    n = max(2048, length(problem.ics))
    x, u = leaf_data(problem, n)
    a, b = xspan(problem)
    L = b - a
    difference(k) = circshift(u, -k) .- circshift(u, k)
    uₓ = (8 .* difference(1) .- difference(2)) .* (n / (12 * L))
    # the slope 1 more tells an h that is flat in uₓ at the data from one that does not read it
    all(eachindex(x)) do i
        all(v -> iszero(D(s -> h(u[i], s, x[i], params), v)), (uₓ[i], uₓ[i] + 1))
    end || return T(Inf)
    hᵤᵤᵤ = [D(v -> hᵤᵤ(v, x[i]), u[i]) for i in eachindex(x)]
    all(iszero, hᵤᵤᵤ) && return T(Inf)
    steepening = -hᵤᵤᵤ .* uₓ
    in_x = [SVector(hᵤₓ(u[i], x[i]), D(y -> hᵤᵤ(u[i], y), x[i])) for i in eachindex(x)]
    all(isfinite, steepening) && all(v -> all(isfinite, v), in_x) ||
        refuse("the derivatives of the density of the Hamiltonian are not finite on the " *
               "initial data")
    # h_ux at the points of the data alone does not decide: a characteristic leaves its point there
    points = range(a, b; length = 2049)
    if all(v -> all(y -> iszero(hᵤₓ(v, y)), points), unique(u))
        shock = inv(maximum(steepening))
        return 0 < shock <= t ? shock : T(Inf)
    end
    # the point of the period, with the derivative of y
    inside(y) = (p = plain_value(y); y - p + min(a + mod(p - a, L), b))
    velocity(q) = (y = inside(q[1]); SVector(hᵤᵤ(q[2], y), -hᵤₓ(q[2], y)))
    # a characteristic (x, u) with its derivative (∂x/∂ξ, ∂u/∂ξ)
    function flow(z)
        q, δ = SVector(z[1], z[2]), SVector(z[3], z[4])
        return vcat(velocity(q), D(ε -> velocity(q + ε * δ), zero(T)))
    end
    first_time = first(timespan(problem))
    unknown = "the time of the shock is unknown: the characteristics of the initial data "
    tol = sqrt(eps(T))
    z = [SVector{4, T}(x[i], u[i], 1, uₓ[i]) for i in eachindex(x)]
    next, slopes = similar(z), flow.(z)
    s, τ = zero(T), t
    for _ in 1:limit
        τ = min(τ, t - s)
        # a NaN fails both tests of the step
        slow = maximum(v -> abs(v[1]), slopes) * τ <= L / 16
        e, shock = slow ? characteristics_step!(next, z, slopes, flow, τ, tol) :
                   (T(Inf), T(Inf))
        if !(e <= tol) || (shock < T(Inf) && τ > (s + τ) / 1000)
            τ /= 2
            τ > 64 * eps(T) * (s + τ) ||
                refuse("$(unknown)cannot be followed past t = $(first_time + s). The density of " *
                       "the Hamiltonian or one of its derivatives is not finite at a point " *
                       "that they reach, or changes too fast there.")
        elseif shock < T(Inf)
            return s + shock
        else
            s += τ
            s >= t && return T(Inf)
            z, next = next, z
            slopes .= flow.(z)
            e <= tol / 64 && (τ *= 2)
        end
    end
    refuse("$(unknown)need more than $limit steps to pass t = $(first_time + s). End the run " *
           "earlier.")
end

# One classical Runge–Kutta step of length τ from z, where the slope is k₁.
function runge_kutta(flow::F, z, k₁, τ) where {F}
    k₂ = flow(z + τ / 2 * k₁)
    k₃ = flow(z + τ / 2 * k₂)
    k₄ = flow(z + τ * k₃)
    return z + τ / 6 * (k₁ + 2k₂ + 2k₃ + k₄)
end

# Two half steps of the characteristics `z` with their `slopes`, written into `next`. It returns the
# largest difference of ∂x/∂ξ from one whole step, relative to 1 + |∂x/∂ξ|, and the time from the
# start of the step to the first zero of ∂x/∂ξ, or `Inf`. A difference that is not within `tol`, a
# NaN included, ends the loop, because the caller then repeats the step.
function characteristics_step!(next, z, slopes, flow::F, τ::T, tol) where {F, T}
    e, shock = zero(T), T(Inf)
    for i in eachindex(z)
        middle = runge_kutta(flow, z[i], slopes[i], τ / 2)
        next[i] = runge_kutta(flow, middle, flow(middle), τ / 2)
        X₀, X₁, X₂ = z[i][3], middle[3], next[i][3]
        whole = runge_kutta(flow, z[i], slopes[i], τ)[3]
        e = max(e, abs(X₂ - whole) / (1 + abs(X₂)))
        e <= tol || break
        if X₁ <= 0
            shock = min(shock, τ / 2 * X₀ / (X₀ - X₁))
        elseif X₂ <= 0
            shock = min(shock, τ / 2 + τ / 2 * X₁ / (X₁ - X₂))
        end
    end
    return e, shock
end
