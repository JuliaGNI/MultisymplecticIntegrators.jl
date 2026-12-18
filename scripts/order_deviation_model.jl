# The order check of the RK4 testset of `test/ansatz/tangent_bubble.jl`, against its model.
# Base Julia only:
#
#     julia --startup-file=no scripts/order_deviation_model.jl
#
# Model: the global error of a symmetric fourth-order method is e(h) = C₄h⁴ (1 + κh² + μh⁴ + ⋯).
# In the truncated model μ = 0, with x = κh₁², the observed orders of the step pairs (h₁, h₁/2)
# and (h₁/2, h₁/4) are
#
#     p₁ − 4 = f(x),  p₂ − 4 = f(x/4),  f(x) = log₂((1 + x)/(1 + x/4)),
#
# so p₂ − 4 = (p₁ − 4)/4 to first order in x, and the remainder
# D(x) = f(x/4) − f(x)/4 = (45/512 x² − 315/4096 x³ + ⋯)/ln 2 is of second order. The check is
#
#     |p₂ − 4 − (p₁ − 4)/4| ≤ 2r/ln 2 + |x̂| |p₁ − 4|/4,  x̂ = (16 − ρ₁)/(ρ₁/4 − 16),  ρ₁ = e₁/e₂,
#
# with |x̂| ≤ 1/2. This script confirms:
#
# 1. the model term |x||f(x)|/4 bounds D on |x| ≤ 1/2, in the truncated model only;
# 2. the μh⁴ term adds −45μh₁⁴/(256 ln 2) to p₂ − 4 − (p₁ − 4)/4 at first order, which the model
#    term does not bound: the check admits it only through the reference allowance 2r/ln 2, up to
#    |μ|h₁⁴ ≈ 512r/45;
# 3. an error δ of the reference, or an error floor ε of the computed results, moves p₂ − p₁/4 by
#    at most ((1 + e₃/e₂) + (e₃/e₂ + e₃/e₁)/4) δ/(e₃ ln 2) ≈ 1.08 δ/(e₃ ln 2) to first order, so
#    the allowance admits a floor up to ε = 2r e₃/1.08;
# 4. at the test's r = 1.3621e-3, the difference of its RK4 results at the fixed steps h₃/8 and
#    h₃/16 relative to e₃, with the errors measured against the result at h₃/16, the check refuses
#    the error h⁴ + c h² from c = 2.4e-6, which the window 4 ± 0.3 passes up to c = 2.1e-4; it
#    refuses a global order 2, passes a pure order 4, and needs |x̂| ≤ 1/2 to refuse a global
#    order 6.
#
# Items 2 and 3 are the check's assumption, which it does not test: what the model leaves out
# stays below the reference allowance. On the test's data the model term is 9e-7, the allowance
# 3.9e-3 and the left side 1.3e-4; the error floor of the computed results is about 1e-14, the
# 1e-5 that it causes remains on the left side with a converged reference, and the allowance
# admits a floor up to 3.4e-12.

f(x) = log2((1 + x) / (1 + x / 4))
D(x) = f(x / 4) - f(x) / 4
x̂(ρ₁) = (16 - ρ₁) / (ρ₁ / 4 - 16)

# x̂ inverts ρ₁ = 16 (1 + x)/(1 + x/4) exactly
@assert all(x -> isapprox(x̂(16 * (1 + x) / (1 + x / 4)), x; atol = 1e-14),
    range(-0.5, 0.5; length = 101))

# 1. the truncated model: the series of D, and the bound |x||f(x)|/4 on |x| ≤ 1/2 with its
# smallest margin
xs = setdiff(range(-0.5, 0.5; length = 1001), 0)
series(x) = (45 / 512 * x^2 - 315 / 4096 * x^3) / log(2)
@assert all(x -> abs(D(x) - series(x)) ≤ x^4, (1e-2, -1e-2, 1e-3, -1e-3))
margin = minimum(x -> abs(x) * abs(f(x)) / 4 / abs(D(x)), xs)
@assert margin > 1
println(
    "truncated model, smallest ratio of the bound |x||f(x)|/4 to |D(x)| on |x| ≤ 1/2: ",
    round(margin; digits = 3))
println("leading ratio as x → 0: ", round((3 / 16) / (45 / 512); digits = 3))

function check(errors, r)
    p₁, p₂ = log2(errors[1] / errors[2]), log2(errors[2] / errors[3])
    lhs = abs(p₂ - 4 - (p₁ - 4) / 4)
    rhs = 2r / log(2) + abs(x̂(errors[1] / errors[2])) * abs(p₁ - 4) / 4
    return (;
        p₁, p₂, lhs, rhs, pass = lhs ≤ rhs, window = all(p -> abs(p - 4) ≤ 0.3, (p₁, p₂)))
end

steps = (0.1, 0.05, 0.025)
# the test's r, from its RK4 results at h₃/8 and h₃/16, Julia 1.13.5
r = 1.3621e-3

# 2. the μh⁴ term, at κ = 0 and m = μh₁⁴: the left side matches −45m/(256 ln 2), the model term
# does not bound it, and the reference allowance admits it up to |m| ≈ 512r/45
withμ(m) = [h^4 * (1 + m * (h / first(steps))^4) for h in steps]
μterm = check(withμ(1e-3), 0.0)
println("μh₁⁴ = 1e-3, r = 0: ", μterm, ", predicted ", 45e-3 / (256 * log(2)))
@assert isapprox(μterm.lhs, 45e-3 / (256 * log(2)); rtol = 1e-2) && !μterm.pass
mmax = 512r / 45
println("μh₁⁴ admitted at the test's r to first order: ", round(mmax; sigdigits = 3))
@assert all(s -> check(withμ(0.9s * mmax), r).pass && !check(withμ(1.1s * mmax), r).pass,
    (1, -1))

# 3. the first-order effect of an error δ of the reference or of the computed results on
# p₂ − p₁/4 at the ratios 16, and the floor that the allowance admits at the test's e₃
coefficient = (1 + 1 / 16) + (1 / 16 + 1 / 256) / 4
println("coefficient of δ/(e₃ ln 2) at the ratios 16: ", round(coefficient; digits = 4))
@assert coefficient < 2
e₃ = 1.3412e-9
println("floor admitted at the test's r and e₃: ", round(2r * e₃ / coefficient; sigdigits = 2))

# 4. the synthetic errors at the test's r
synthetic = check([h^4 + 2e-4 * h^2 for h in steps], r)
println("synthetic h⁴ + 2e-4 h²: ", synthetic)
@assert !synthetic.pass && synthetic.window
h²term(c) = check([h^4 + c * h^2 for h in steps], r)
@assert h²term(2.4e-6).pass && !h²term(2.5e-6).pass
@assert h²term(2.0e-4).window && !h²term(2.1e-4).window
println("the check refuses h⁴ + c h² from c between 2.4e-6 and 2.5e-6; ",
    "the window from c between 2.0e-4 and 2.1e-4")
second = check([h^2 for h in steps], r)
println("global order 2: ", second)
@assert !second.pass
fourth = check([h^4 for h in steps], 0.0)
println("pure order 4: ", fourth)
@assert fourth.pass
# the bound holds only where the expansion in x does, so the test also asks |x̂| ≤ 1/2: a global
# order 6 makes x̂ infinite and the bound vacuous, and only that condition refuses it
sixth = check([h^6 for h in steps], r)
println("global order 6: ", sixth, ", x̂ = ", x̂(64.0))
@assert sixth.pass && !(abs(x̂(64.0)) ≤ 1 / 2)
