# The data-derived order check of the RK4 testset of `test/ansatz/tangent_bubble.jl`, against its
# model. Base Julia only:
#
#     julia --startup-file=no scripts/order_deviation_model.jl
#
# Model: the global error of a symmetric fourth-order method is e(h) = C₄h⁴ (1 + κh² + O(h⁴)).
# With x = κh₁² the observed orders of the step pairs (h₁, h₁/2) and (h₁/2, h₁/4) are
#
#     p₁ − 4 = f(x),  p₂ − 4 = f(x/4),  f(x) = log₂((1 + x)/(1 + x/4)),
#
# so p₂ − 4 = (p₁ − 4)/4 to first order in x, and the remainder
# D(x) = f(x/4) − f(x)/4 = (45/512 x² − 315/4096 x³ + ⋯)/ln 2 is of second order. The check
#
#     |p₂ − 4 − (p₁ − 4)/4| ≤ 2r/ln 2 + |x̂| |p₁ − 4|/4,  x̂ = (16 − ρ₁)/(ρ₁/4 − 16),  ρ₁ = e₁/e₂,
#
# bounds D by |x||f(x)|/4, which this script confirms on |x| ≤ 1/2 together with the ratio, and
# the reference's error δ ≤ r e₃ moves p₂ − p₁/4 by at most
# ((1 + e₃/e₂) + (e₃/e₂ + e₃/e₁)/4) r/ln 2 ≈ 1.08 r/ln 2 to first order. It also confirms that the
# synthetic defect e(h) = h⁴ + 2e-4 h² fails the check while it passes the window 4 ± 0.3, that a
# global order 2 fails it, that a pure order 4 passes with the factor of x̂ at zero, and that a
# global order 6 needs the regime condition |x̂| ≤ 1/2 to fail.

f(x) = log2((1 + x) / (1 + x / 4))
D(x) = f(x / 4) - f(x) / 4
x̂(ρ₁) = (16 - ρ₁) / (ρ₁ / 4 - 16)

# x̂ inverts ρ₁ = 16 (1 + x)/(1 + x/4) exactly
@assert all(x -> isapprox(x̂(16 * (1 + x) / (1 + x / 4)), x; atol = 1e-14),
    range(-0.5, 0.5; length = 101))

# the series of D, and the bound |x||f(x)|/4 on |x| ≤ 1/2 with its smallest margin
xs = setdiff(range(-0.5, 0.5; length = 1001), 0)
series(x) = (45 / 512 * x^2 - 315 / 4096 * x^3) / log(2)
@assert all(x -> abs(D(x) - series(x)) ≤ x^4, (1e-2, -1e-2, 1e-3, -1e-3))
margin = minimum(x -> abs(x) * abs(f(x)) / 4 / abs(D(x)), xs)
@assert margin > 1
println("smallest ratio of the bound |x||f(x)|/4 to |D(x)| on |x| ≤ 1/2: ", round(margin; digits = 3))
println("leading ratio as x → 0: ", round((3 / 16) / (45 / 512); digits = 3))

# the first-order effect of the reference's error δ = r e₃ on p₂ − p₁/4 at the ratios 16
coefficient = (1 + 1 / 16) + (1 / 16 + 1 / 256) / 4
println("coefficient of r/ln 2 at the ratios 16: ", round(coefficient; digits = 4))
@assert coefficient < 2

function check(errors, r)
    p₁, p₂ = log2(errors[1] / errors[2]), log2(errors[2] / errors[3])
    lhs = abs(p₂ - 4 - (p₁ - 4) / 4)
    rhs = 2r / log(2) + abs(x̂(errors[1] / errors[2])) * abs(p₁ - 4) / 4
    return (;
        p₁, p₂, lhs, rhs, pass = lhs ≤ rhs, window = all(p -> abs(p - 4) ≤ 0.3, (p₁, p₂)))
end

steps = (0.1, 0.05, 0.025)
synthetic = check([h^4 + 2e-4 * h^2 for h in steps], 1e-2)
println("synthetic h⁴ + 2e-4 h²: ", synthetic)
@assert !synthetic.pass && synthetic.window
second = check([h^2 for h in steps], 1e-2)
println("global order 2: ", second)
@assert !second.pass
fourth = check([h^4 for h in steps], 0.0)
println("pure order 4: ", fourth)
@assert fourth.pass
# the bound holds only where the expansion in x does, so the test also asks |x̂| ≤ 1/2: a global
# order 6 makes x̂ infinite and the bound vacuous, and only that condition refuses it
sixth = check([h^6 for h in steps], 1e-2)
println("global order 6: ", sixth, ", x̂ = ", x̂(64.0))
@assert sixth.pass && !(abs(x̂(64.0)) ≤ 1 / 2)
