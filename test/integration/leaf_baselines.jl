using ForwardDiff
using GeometricIntegratorsBase: GeometricIntegrator, cache
using MultisymplecticIntegrators
using Random: Xoshiro
using Test

# `scripts/leaf_baselines.jl` is no part of the package, so it is tested through its file.
module LeafBaselines
include(joinpath(@__DIR__, "..", "..", "scripts", "leaf_baselines.jl"))
end
const B = LeafBaselines
const REF = B.LeafReferences

# Laws with other data than those of the tables: 1 + 0.4 sin 2πx, whose Burgers shock is at 0.398.
smooth(x) = 1 + 0.4sinpi(2x)
function smooth_burgers(t, x)
    ξ = x
    for _ in 1:200
        ξ = x - t * smooth(ξ)
    end
    return smooth(ξ)
end
smooth_speed(t, x) = (ξ = REF.foot(t, x); smooth(ξ) * REF.speed(ξ) / REF.speed(x))
function smooth_law(h, u; T = 0.2, steps = (20, 5))
    a, start = B.WarpedWave{4}(), [0.25, 0.0, 0.0, 0.0]
    θ₀ = B.fit_parameters(a, B.exact_law(h, u, 1, 1, 1), start)
    return B.Law(;
        name = "smooth", h, u, T, steps, ansatz = a, θ₀, numbers = 4, data = smooth)
end
const LAWS = (smooth_law(B.transport, (t, x) -> smooth(x - t)),
    smooth_law(B.variable_speed, smooth_speed), smooth_law(B.burgers, smooth_burgers))
# two solitons of other heights, over a short time
const SOLITONS = let law = B.kdv_law(0.9, 0.6)
    B.Law(; (k => getfield(law, k) for k in fieldnames(B.Law))..., T = 0.8, steps = (8, 2))
end
relative_error(f, law, t) = B.error_of(f, law, t) / B.norm₂(x -> law.u(t, x), law.L)
final_error(law, r) = B.error_of(last(r.states), law, law.T)
order(e) = log2(e[1] / e[2])
# the cells of a line of a table
split_line(l) = split(strip(l, ['|', ' ', '\n']), " | ")

@testset "Leaf baselines" begin
    @testset "Splines" begin
        # a cubic is reproduced where the period does not enter
        f = B.interpolant([x^3 - x for x in B.grid(64, 1.0)], 1.0)
        @test maximum(x -> abs(f(x) - (x^3 - x)), 0.4:0.013:0.6) < 1e-9
        g = B.Spline([0.3, -1.2, 0.7, 1.9, -0.4, 0.8, -0.1], 0.03, 2.0)
        @test maximum(abs, B.closest(7, g, 2.0, 0.03).c .- g.c) < 1e-12
        @test g(0.3) ≈ g(2.3) ≈ g(-1.7)
        # the integrals against closed forms: each B-spline has the integral L/n, and the wave has
        # ∫u²/2 = 0.54 and ∫uₓ² = 0.32π²
        @test B.integral((u, w, x) -> u, g) ≈ 2sum(g.c) / 7
        u = B.interpolant(smooth.(B.grid(32, 1.0)), 1.0)
        @test B.integral((u, w, x) -> u^2 / 2, u) ≈ 0.54 rtol = 1e-5
        @test B.integral((u, w, x) -> w^2, u) ≈ 0.32π^2 rtol = 1e-3
    end

    @testset "The densities of the slabs" begin
        for law in LAWS
            d, params = B.doubled(law.h)
            p = haskey(params, :x) ? (; x = 0.3) : params
            u, v, w = [1.3, 0.7], [0.2, -0.4], [-0.6, 0.9]
            q = MultisymplecticIntegrators.derivatives(d, u, v, w, p)
            @test collect(q.u) ≈ ForwardDiff.gradient(y -> d(y, v, w, p), u)
            @test collect(q.v) ≈ ForwardDiff.gradient(y -> d(u, y, w, p), v)
            @test collect(q.w) ≈ ForwardDiff.gradient(y -> d(u, v, y, p), w)
        end
    end

    @testset "$(nameof(law.h)): every method converges to the solution" for law in LAWS
        slab(n) = B.slab_method(law, n)
        fine = slab(64).run(law, 20; until = law.T)
        @test fine.converged
        coarse = slab(64).run(law, 10; until = law.T)
        @test 1.7 < order((final_error(law, coarse), final_error(law, fine))) < 2.3
        # each step evaluates the density in each cell
        @test fine.evaluations > 20 * 64
        # at a fixed ratio of step and cell: the order 4 of the interpolation less 1 for the steps
        e = [final_error(law, B.semi_lagrangian_run(n)(law, n; until = law.T))
             for n in (64, 128)]
        @test 2.5 < order(e) < 3.5
        law.h === B.variable_speed && continue
        r = B.moving_method(law, 15).run(law, 20; until = law.T)
        @test r.converged
        @test final_error(law, r) < 1e-2
        # the shift of the trace is that of the values: the spline goes through them
        @test last(r.states).s != 0
        @test final_error(law, r) < final_error(law, B.slab_run(B.fixed_splines(4, 1.0))(
            law, 20; until = law.T))
    end

    @testset "The invariants of a run" begin
        transport, _, burgers = LAWS
        r = B.slab_method(transport, 8).run(transport, 20; until = 0.2)
        # the midpoint rule keeps the quadratic invariant and the mass of the fixed splines
        @test B.drift(r.J) < 1e-12
        @test B.drift(r.mass) < 1e-12
        # the interpolation does not
        @test B.drift(B.semi_lagrangian_run(8)(transport, 20; until = 0.2).J) > 1e-6
        # the co-moving splines keep the mass of their own projection. The interpolant has another
        # mass where the data have a harmonic of the number of cells
        harmonics(x) = exp(sinpi(2x))
        law = B.Law(; name = "harmonics", h = B.transport, u = (t, x) -> harmonics(x - t),
            T = 0.2, steps = (8, 2), transport.ansatz, transport.θ₀, numbers = 4,
            data = harmonics)
        @test B.drift(B.moving_method(law, 4).run(law, 8; until = 0.2).mass) < 1e-12
        r = B.leaf_method(burgers).run(burgers, 20; until = 0.2)
        @test r.converged
        @test B.drift(r.J) < 1e-12
        @test 0 < B.drift(r.H) < 1e-2
    end

    @testset "Korteweg–de Vries" begin
        # one soliton with κ = 0.7 on the period 20: exact up to its tails
        κ, L = 0.7, 20.0
        a, θ₀ = B.Atoms(tanh, (24κ,), L), [10.0, 1 / κ]
        u(t, x) = B.density(a, [10 + 4κ^2 * t, 1 / κ], x)
        law = B.Law(;
            name = "soliton", h = B.kdv, u, L, T = 1.0, steps = (20, 10), ansatz = a, θ₀,
            numbers = 3, nodes = 128, data = x -> u(0.0, x))
        e = map((4, 16, 32)) do n
            r = B.box_run(n)(law, 20; until = 1.0)
            @test r.converged
            @test B.drift(r.mass) < 1e-10
            @test r.free < 1
            @test r.evaluations ≥ 2n * r.iterations
            final_error(law, r) / B.norm₂(x -> u(1.0, x), L)
        end
        @test e[3] < 2e-2
        @test order(e[2:3]) > 2
        # two steps of a very short run bring the scheme back to its start, so H, J and the error of
        # the start in a row are those of the state after them. After one step J is another
        for n in (4, 16)
            r = B.box_run(n)(law, 2; until = 1e-6)
            @test r.converged
            @test r.H[3] ≈ r.H[1] rtol = 1e-4
            @test r.J[3] ≈ r.J[1] rtol = 1e-4
            @test abs(r.J[2] / r.J[1] - 1) > 1e-3
            @test B.row(law, B.box_method(law, n), 2).start ≈
                  relative_error(r.states[3], law, 0.0) rtol = 1e-4
            # J is that of the values of u that the scheme itself holds
            p, ū, _ = B.box_problem(law, n, 2; until = 1e-6)
            c = cache(GeometricIntegrator(p, B.GaussLegendreMRK(1, 2)))
            q = MultisymplecticIntegrators.image_basis(p.K)[2, :]
            held = [ū + q' * c.a_init[:, m, j] for m in 1:2, j in 1:n]
            @test r.J[1] ≈ sum(abs2, held) * L / 4n
            @test length(c.x) == B.box_method(law, n).unknowns
        end
        # the free part of φ stays small and the factorization is stable at the large step
        r = B.box_run(24)(B.kdv_law(), 10; until = 2.0)
        @test r.converged
        @test B.drift(r.mass) < 1e-10
        @test r.free < 1
        # the smallest size of the tables has a solution at the first steps of the two solitons
        @test B.box_run(4)(B.kdv_law(), 5; until = 0.25).converged
    end

    @testset "The best fits" begin
        # the L² distance of a wave from the cubic splines on n cells is h⁴ ‖u⁗‖ √(|B₈|/8!) up to
        # terms of higher order, with the Bernoulli number B₈ = −1/30
        law, n = LAWS[1], 32
        r = B.slab_method(law, n).run(law, 4; until = law.T)
        distance = 0.4(2π / n)^4 / √2 * √(1 / 30 / factorial(8))
        @test B.slab_method(law, n).best(law.T, r, 4) ≈ distance rtol = 0.05
        # the best fit of a co-moving spline is the smallest over the shift of the run and 16 shifts
        # in a cell
        moving = B.moving_method(law, 8)
        r = moving.run(law, 4; until = law.T)
        fit(law, s) = B.error_of(B.closest(8, x -> law.u(law.T, x), 1.0, s), law, law.T)
        @test moving.best(law.T, r, 4) ≤ fit(law, last(r.states).s)
        pulse = B.transport_law()
        fits = [fit(pulse, j / 128) for j in 0:15]
        unshifted = (; states = [B.Spline(zeros(8), 0.0, 1.0)])
        @test B.moving_method(pulse, 8).best(pulse.T, unshifted, 0) ≈ minimum(fits)
        @test minimum(fits) < 0.98fits[1]
        # the state of the run is a candidate of the leaf family's best fit
        r = B.leaf_method(law).run(law, 4; until = law.T)
        @test B.leaf_method(law).best(law.T, r, 4) ≤ final_error(law, r) * (1 + 1e-6)
        # the fits of the warped wave have local minima: starts of another seed find no closer state
        law = B.burgers_law(8)
        r = B.leaf_method(law).run(law, 18; until = law.T)
        rng = Xoshiro(7)
        others = [last(r.θ) .+ 0.1 .* randn(rng, 8) for _ in 1:24]
        lowest = first(B.projection(law.ansatz, law.u, law.L, law.T, others...))
        @test B.leaf_method(law).best(law.T, r, 18) ≤ 1.001lowest
        # two solitons after the collision: the fit from two atoms that overlap stays at a distance of
        # 0.94, and the fits from the other starts of the closest state stay at 0.34
        law = B.kdv_law()
        scale = B.norm₂(x -> law.u(law.T, x), law.L)
        for θ in ([44.0, 1.25, 41.0, 2.0], [14.56, 1.25, 58.0, 2.0])
            @test B.leaf_method(law).best(law.T, (; θ = [θ]), 0) / scale < 1e-6
        end
        # the solution stays in the window of the period, with its mass 24(κ₁ + κ₂)
        @test law.L / 1024 * sum(x -> law.u(law.T, x), B.grid(1024, law.L)) ≈ 31.2 rtol = 1e-6
    end

    @testset "The rows" begin
        transport, speed, burgers = LAWS
        # the sizes 4 and 16 of the multisymplectic scheme
        chosen(law) = law.h === B.kdv ? B.methods(law)[[1, 2, 4]] : B.methods(law)
        for law in (LAWS..., SOLITONS), m in chosen(law)

            r = B.row(law, m, 8)
            @test r.converged
            # the translation of the leaf family is exact, so its time error is at round-off
            exact = law.h === B.transport && m.name == "leaf"
            @test (exact ? 0 ≤ r.time : 0 < r.time) && r.time < 1
            # the state of the run is a candidate of the best fit
            @test all(≥(1 - 1e-6), r.factors)
            @test length(r.factors) == 4
            @test r.times ≈ law.T .* (1:4) ./ 4
            @test length(split_line(B.table_line(r))) == 19
        end
        # the best state of the multisymplectic scheme is the closest spline on its own grid
        for n in (4, 16)
            r = B.row(SOLITONS, B.box_method(SOLITONS, n), 8)
            fit = B.closest(n, x -> SOLITONS.u(SOLITONS.T, x), SOLITONS.L)
            @test last(r.bests) ≈ relative_error(fit, SOLITONS, SOLITONS.T)
        end
        # the slab starts from the interpolant, whose error for a wave is
        # h⁴ ‖u⁗‖ √(|B₈|/8! + (B₄/4!)²) up to terms of higher order, with B₄ = B₈ = −1/30
        distance = 0.4(2π / 32)^4 / √2 * √(1 / 30 / factorial(8) + (1 / 30 / 24)^2)
        r = B.row(transport, B.slab_method(transport, 32), 4)
        @test r.start ≈ distance / √1.08 rtol = 0.05
        # a constant speed gives the foot in the first iteration and the second confirms it: with the
        # value at the foot, three evaluations at each of the 8 points
        r = B.semi_lagrangian_run(8)(transport, 5; until = 0.2)
        @test (r.iterations, r.evaluations) == (2 * 5, 3 * 8 * 5)
        # the evaluations of the leaf method are all calls of the density in `integrate`
        h = B.Counted(B.burgers)
        p = B.exact_law(h, burgers.u, 1.0, 0.2, 0.04; burgers.data)
        method = MultisymplecticIntegrators.LeafMethod(
            burgers.ansatz, burgers.θ₀; burgers.nodes)
        h.calls[] = 0
        MultisymplecticIntegrators.integrate(p, method)
        @test B.leaf_run(burgers, 5; until = 0.2).evaluations == h.calls[] > 0
        # a step that is not a multiple of T/4 takes the steps next to it, for both steps of a table
        @test B.row(transport, B.slab_method(transport, 8), 18).times ≈ [4, 9, 14, 18] ./ 90
        # no value at round-off is printed
        slab = B.slab_method(transport, 8)
        r = (; B.row(transport, slab, 4)..., time = 3e-14, J = 2e-13)
        @test split_line(B.table_line(r))[[12, 14]] == ["< 1e-12", "< 1e-12"]
        @test !occursin(r"e-1[3-9]", B.table_line(r))
        # the largest factor and the time of it, and the bound of three
        r = (; r..., factors = [1.5, 3.5, 2.0, 1.0], times = [0.05, 0.1, 0.15, 0.2])
        @test split_line(B.table_line(r))[8:11] == ["1.00", "3.50", "0.1", "no"]
        r = (; r..., factors = [1.5, 3.0, 2.0, 2.5])
        @test split_line(B.table_line(r))[8:11] == ["2.50", "3.00", "0.1", "yes"]
        # a factor from 1000 on has two digits
        @test B.ratio.((999.0, 2.1e8)) == ("999.00", "2.1e+08")
        # the energy in the table of the chart has a sign, and no value at round-off either
        r = (; name = "chart", lowest = -2e-3, highest = 0.0, last = -3e-14, J = 2e-13,
            distance = 1e-3, seconds = 1.0)
        @test split_line(B.chart_line(r)) ==
              ["chart", "-2.0e-03", "< 1e-12", "< 1e-12", "< 1e-12", "1.0e-03", "1"]
        # where only the run with half the step does not converge, only the time error is missing
        halved = (; slab...,
            run = (law, n; until) -> begin
                r = slab.run(law, n; until)
                (; r..., converged = r.converged && n != 16)
            end)
        cells = split_line(B.table_line(B.row(transport, halved, 8)))
        @test findall(==("–"), cells) == [12]
        @test cells[19] == "converged"

        names(law) = join((m.name for m in B.methods(law)), "; ")
        @test occursin("co-moving", names(transport)) &&
              occursin("co-moving", names(burgers))
        @test !occursin("co-moving", names(speed))
        # the baselines store the numbers of the leaf method first, and no size stores fewer
        for law in (B.transport_law(), B.speed_law(), B.burgers_law(6))
            numbers = [m.numbers for m in B.methods(law)]
            ladder = law.numbers .* [1, 2, 4, 8]
            families = law.h === B.variable_speed ? 2 : 3
            @test numbers == [law.numbers; repeat(ladder, families)]
        end
        @test [m.numbers for m in B.methods(B.burgers_law(4))] ==
              [4; [4, 8, 16, 32]; [5, 8, 16, 32]; [4, 8, 16, 32]]
        @test [m.numbers for m in B.methods(B.kdv_law())] == [6, 16, 32, 64, 128, 256, 512]
        # the unknowns of a solve: two states of the parameters, two fields and one shift for the
        # splines, one value for the semi-Lagrangian method, twelve in a cell for the
        # multisymplectic scheme
        unknowns(law) = [m.unknowns for m in B.methods(law)]
        fixed, moving = [18, 36, 72, 144], [17, 35, 71, 143]
        @test unknowns(B.transport_law()) == [12; fixed; moving; [9, 18, 36, 72]]
        @test unknowns(B.speed_law()) == [12; fixed; [9, 18, 36, 72]]
        @test unknowns(B.burgers_law(4)) ==
              [8; [8, 16, 32, 64]; [9, 15, 31, 63]; [4, 8, 16, 32]]
        @test unknowns(B.kdv_law()) == [8, 48, 96, 192, 384, 768, 1536]
        # both steps, for every method
        for law in (B.transport_law(), B.speed_law(), B.burgers_law(4), B.kdv_law())
            @test law.steps[1] == 4law.steps[2]
        end
        # a run that does not converge shows no errors: a step of 0.7 is beyond the shock, and the
        # iteration for a foot makes all its 200 iterations
        steep = smooth_law(B.burgers, smooth_burgers; T = 0.7)
        r = B.row(steep, B.semi_lagrangian_method(steep, 16), 1)
        @test !r.converged
        cells = split_line(B.table_line(r))
        @test cells[1:4] == ["semi-Lagrangian, `n = 16`", "16", "16", "0.7"]
        @test all(==("–"), cells[5:15])
        @test cells[16] == "200" && cells[19] == "not converged"
        @test isempty(r.factors)
    end

    @testset "Steps far beyond those of the tables" begin
        sine = B.Law(;
            name = "sine", h = B.burgers, u = (t, x) -> 0.2 + sinpi(2x), T = 1.0,
            steps = (4, 1), ansatz = B.WarpedWave{4}(), θ₀ = [0.25, 0.0, 0.0, 0.0], numbers = 4,
            data = x -> 0.2 + sinpi(2x))
        @test !B.slab_method(sine, 8).run(sine, 2; until = 10.0).converged
        @test !B.box_run(8)(B.kdv_law(), 2; until = 40.0).converged
    end

    @testset "A run that ends early" begin
        # four Gaussian atoms have a nearly singular form for the wave of the Burgers tables
        θ = [0.15, 0.18, 0.35, 0.18, 0.65, 0.25, 0.9, 0.25]
        a = B.Atoms(B.erf, (0.3, 0.3, 0.2, 0.2), 1.0)
        wave = B.burgers_law(4)
        θ₀ = B.fit_parameters(a, B.exact_law(B.burgers, wave.u, 1, 1, 1), θ)
        early = B.Law(; name = "early", h = B.burgers, wave.u, wave.T, steps = (72, 18),
            ansatz = a, θ₀, numbers = 12, data = wave.data)
        r = @test_logs (:warn, r"The run stops at timestep") match_mode=:any B.leaf_run(
            early, 72; until = early.T)
        @test length(r.states) < 73
        @test !r.converged
        # each of the two conditions alone
        run(converged, n) = (; stats = (; converged), traces = 1:n)
        @test B.finished(run([true, true], 2), 2)
        @test !B.finished(run([true, false], 2), 2)
        @test !B.finished(run([true], 1), 2)
    end

    @testset "The chart" begin
        leaf, chart, midpoint = B.chart_runs(; n = 1)
        @test leaf.J < 1e-12 && chart.J < 1e-9
        @test all(r -> r.distance < 1e-2, (leaf, chart, midpoint))
        # the change of H is 0 at the start, and that of the one step is its other extreme
        for r in (leaf, chart, midpoint)
            @test (r.lowest, r.highest) == minmax(0.0, r.last)
            @test r.last != 0
        end
        # three different steps, which differ by their errors of the order 3 in h
        @test allunique(round(r.distance; sigdigits = 4) for r in (leaf, chart, midpoint))
        @test length(split_line(B.chart_line(chart))) == 7
        # where the atoms meet, the iteration in the chart needs more than 20 iterations
        @test B.chart_runs(; from = 13.0, n = 1)[2].J < 1e-9
    end

    @testset "The files" begin
        assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
        @test B.arguments(["kdv"])[2] == ["kdv"]
        @test samefile(dirname(B.arguments(["kdv"])[1]), dirname(assets))
        @test B.arguments(["--out", "a", "speed", "chart"]) == ("a", ["speed", "chart"])
        mktempdir() do dir
            cd(dir) do
                for args in (String[], ["heat"], ["kdv", "heat"], ["--out"], ["--out", "a"],
                    ["kdv", "--out", "a"])
                    @test_throws r"^ArgumentError: .*transport.*speed.*burgers.*kdv.*chart" B.main(args)
                end
                @test isempty(readdir())
            end
        end
        # structural checks on the committed tables (header and row count; the full study is not
        # re-run here)
        for (part, n) in ("transport" => 26, "speed" => 18, "burgers" => 78, "kdv" => 14)
            lines = readlines(joinpath(assets, "leaf_$part.md"))
            @test count(startswith("| "), lines) == n + 1
            @test endswith(lines[1], split(B.HEADER, '\n')[1])
        end
        lines = readlines(joinpath(assets, "leaf_chart.md"))
        @test count(startswith("| "), lines) == 4
        @test lines[1] == split(B.CHART_HEADER, '\n')[1]
    end
end
