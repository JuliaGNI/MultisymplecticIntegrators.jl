using MultisymplecticIntegrators
using SpecialFunctions: besseli, ellipe, ellipk
using Test

# `scripts/cell_comparison.jl` is no part of the package, so it is tested through its file.
include(joinpath(@__DIR__, "..", "..", "scripts", "cell_comparison.jl"))

# A run of the comparison with an error and nothing else.
fake(N, density, error; status = "complete") = (; N, density, error, status)

# The rows of the table with the given header in a text, as lists of their entries.
function table_rows(text, header)
    first_line = first(split(header, '\n'))
    lines = split(last(split(text, first_line; limit = 2)), '\n')
    return [strip.(split(strip(l, ['|', ' ']), " | "))
            for l in Iterators.takewhile(startswith("|"), lines[3:end])]
end

# The text of a table of the manual. `readlines` drops the line ends, so a checkout with CRLF gives
# the same text as one with LF.
function manual_table(part)
    path = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "cells_$part.md")
    return join(readlines(path), '\n')
end

@testset "Cell comparison" begin
    @testset "The references: $part" for part in (:wave, :kinks)
        s = PROBLEMS[part]()
        # the equation and the initial velocity by differences of the closed form in t and x
        h = 2e-3 * s.L
        second(f) = (-f(2h) + 16f(h) - 30f(0.0) + 16f(-h) - f(-2h)) / 12h^2
        first_(f) = (-f(2h) + 8f(h) - 8f(-h) + f(-2h)) / 12h
        problem = study_problem(s, COMMON, 4)
        size = part === :wave ? 100 : 1         # of the second derivatives
        for t in (0.0, 0.37 * s.L), x in range(0, s.L; length = 41)

            force = part === :wave ? s.forcing(t, x, nothing) : -sin(exact(s, t, x))
            @test second(d -> exact(s, t + d, x)) - second(d -> exact(s, t, x + d))≈force atol=1e-4size
            data = problem.ics_function([x], problem.params)
            @test only(data.u) ≈ exact(s, 0.0, x) rtol = 1e-14
            @test only(data.v)≈first_(d -> exact(s, d, x)) atol=1e-5
            @test only(data.w)≈first_(d -> exact(s, 0.0, x + d)) atol=1e-5
        end
        @test exact(s, 0.2, 0.3) ≈ exact(s, 0.2, 0.3 + s.L) rtol = 1e-12
        κ² = 4 / 3
        m = MODULUS^2
        energy = part === :wave ? 1.25π^2 * besseli(1, 2) :
                 # ∫ (1 + v²) g′²/2 + 2 dn² over a period, with cn² and dn² by E and K
                 1.25 * 8 * sqrt(κ²) * (ellipe(m) - (1 - m) * ellipk(m)) +
                 8 * ellipe(m) / sqrt(κ²)
        @test exact_energy(s) ≈ energy rtol = 1e-12
    end
    @test first(elliptic(MODULUS)) ≈ ellipk(MODULUS^2) rtol = 1e-14
    # the two numbers of the text below the table
    @test kinks().L ≈ 15.573 atol = 1e-3
    @test exact_energy(kinks()) ≈ 18.445 atol = 1e-3

    @testset "The settings" begin
        @test keys(STUDY) == keys(CELLS)
        # the largest step ratios of the page on the cells
        @test map(cell -> Float64(cell.own), values(STUDY)) ==
              (0.35, 0.2625, 0.175, 0.175, 0.1125, 0.175)
        @test COMMON == 3 // 40
        @test map(cell -> cell.common_sizes, values(STUDY)) ==
              ((8, 12, 17, 25), (7, 10, 14, 20), (6, 9, 13, 18), (6, 9, 13, 18),
            (7, 10, 14, 19), (7, 10, 14, 19))
        @test map(cell -> cell.own_sizes, values(STUDY)) ==
              ((16, 24, 36, 54), (12, 18, 26, 38), (9, 13, 18, 26), (9, 13, 18, 26),
            (6, 9, 12, 18, 24), (10, 14, 20, 28))
        @test FLOOR == 1e-10
        @test cell_unknowns.(keys(CELLS)) == (14, 21, 27, 28, 23, 23)
        @test cell_stored.(keys(CELLS)) == (4, 6, 6, 8, 6, 6)
        densities(name, ratio, sizes) = extrema(N -> cell_unknowns(name) * N^2 / ratio, sizes)
        for (name, cell) in pairs(STUDY)
            @test all(N -> steps_of(COMMON, N) > 0, cell.common_sizes)
            @test all(N -> steps_of(cell.own, N) > 0, cell.own_sizes)
            # the sizes of the cell enclose the densities at which the comparison reads it
            for ((low, high), (a, b)) in (
                (densities(:P4f, COMMON, STUDY.P4f.common_sizes),
                densities(name, COMMON, cell.common_sizes)),
                (densities(:P4f, STUDY.P4f.own, STUDY.P4f.own_sizes),
                densities(name, cell.own, cell.own_sizes)))
                @test a ≤ low && high ≤ b
            end
        end
        @test_throws r"^ArgumentError: 4 cells at the step ratio 9//80 do not end at T" steps_of(
            9 // 80, 4)
    end

    @testset "The measures of a known field" begin
        s, N = wave(), 4
        problem = study_problem(s, COMMON, N)
        method = cell_method(CELLS.P4, Float64, N)
        basis = CellBasis(ansatz(method), problem)
        z = 2 .* first(gauss_legendre(8, Float64)) .- 1
        at = [(τ, ξ) for τ in z for ξ in z]
        # the coefficients of the constant 1 and of the coordinate ξ in a cell
        one_, slope = (first(cell_values(basis, at)) \ [f(p[2]) for p in at]
        for f in (one, identity))
        nq, steps = length(space_quadrature_nodes(ansatz(method))), 20
        trace(C, v) = (u = zeros(nq), v = fill(v, nq), w = zeros(nq), coefficients = C)
        size = besseli(0, 2)                    # the mean of the square of the solution
        still = measures(s, problem, method,
            [trace(zeros(length(one_), N), sqrt(n)) for n in 1:steps])
        @test still.error ≈ 1 && still.last ≈ 1 && still.largest ≈ 1
        @test still.space_jump == 0
        # the first face alone, against the data at t = 0
        @test still.time_jump ≈ sqrt(1 / steps) rtol = 1e-6
        # the energy n/2 of slab n, from 1 to 20; a tenth holds two slabs
        @test still.energy ≈ 19
        @test still.drift ≈ (19.5 - 1.5) / 2 / exact_energy(s)
        # the field x, whose one jump is that at the ends of the interval
        saw = hcat(((k - 0.5) / N .* one_ .+ slope ./ 2N for k in 1:N)...)
        @test measures(s, problem, method, [trace(saw, 1.0) for _ in 1:steps]).space_jump ≈
              sqrt(1 / N / size) rtol = 1e-6
        # a field that is 0 but for the last slab, which is 30: the error of that slab is above ten
        # times the solution, and that of the whole run is not
        burst = measures(s, problem, method,
            [trace((n == steps ? 30.0 : 0.0) .* repeat(one_, 1, N), 1.0) for n in 1:steps])
        @test burst.largest > 10 && burst.last > 10
        @test burst.error < 10
        # the energies 1/2, 2/2 and 3/2 of a run with fewer than ten slabs
        short = [trace(zeros(length(one_), N), sqrt(n)) for n in 1:3]
        @test measures(s, problem, method, short).drift ≈ 1 / exact_energy(s)
    end

    @testset "The order" begin
        power(p) = [fake(N, 1.0, 3.0 * float(N)^-p) for N in (8, 12, 17, 25)]
        @test fitted_order(power(4.3)) ≈ 4.3
        @test fitted_order(reverse(power(4.3))) ≈ 4.3
        # the coarsest size has no part in it
        rest = [fake(8, 1.0, NaN; status = "lost"); power(4)[2:4]]
        @test fitted_order(rest) ≈ 4 && fitted_order(reverse(rest)) ≈ 4
        # a lost run has an error, which has no part in an order either
        @test isnan(fitted_order([power(4)[1:3];
                                  fake(25, 1.0, 3.0 / 25^4; status = "lost")]))
        # a power law whose finest error, or none, lies below the floor
        above(a) = [fake(N, 1.0, a * FLOOR * (25 / N)^4) for N in (8, 12, 17, 25)]
        @test isnan(fitted_order(above(0.5))) && fitted_order(above(2)) ≈ 4
        @test isnan(fitted_order(power(4)[1:2]))
        # orders of 4 and 4.4, and of 4 and 4.6
        bent(q) = [fake(1, 1.0, 1.0), fake(2, 1.0, 2.0^-4), fake(4, 1.0, 2.0^(-4 - q))]
        @test fitted_order(bent(4.4)) ≈ 4.2
        @test isnan(fitted_order(bent(4.6)))
        # on both sides of the bound 0.5
        @test fitted_order(bent(4.49)) ≈ 4.245
        @test isnan(fitted_order(bent(4.51)))
    end

    @testset "The comparison" begin
        own = [fake(N, 10.0 * N^2, 2.0 * N^-4.0) for N in (4, 6, 8, 10)]
        other = [fake(N, 7.0 * N^2, 5.0 * N^-3.0) for N in (4, 7, 9, 13)]
        # a power law is exact under the interpolation
        @test error_ratios(own, other) ≈
              [2.0 * N^-4.0 / (5.0 * (sqrt(10 / 7) * N)^-3.0) for N in (4, 6, 8, 10)]
        @test error_ratios(own, own) == ones(4)
        @test error_ratios(reverse(own), reverse(other)) == error_ratios(own, other)
        @test isnan(error_at(other, 7.0 * 3.9^2)) && isnan(error_at(other, 7.0 * 13.1^2))
        lost = [other[1:2]; fake(9, 7.0 * 81, 20.0; status = "lost"); other[4]]
        @test isnan.(error_ratios(own, lost)) == [false, true, true, true]
        @test isnan(error_at(lost, 7.0 * 81))
        @test isnan.(error_ratios([own[1:3]; fake(10, 1000.0, 20.0; status = "lost")], other)) ==
              [false, false, false, true]
        @test difference([1.3, 0.8, 0.5, 0.79]) == "smaller"
        @test difference([0.5, 0.81, 0.5, 0.5]) == "no clear difference"
        @test difference([0.5, 1.25, 2.0, 1.3]) == "larger"
        @test difference([2.0, 1.24, 2.0, 2.0]) == "no clear difference"
        @test difference([NaN, 0.5, 0.5, 0.5]) == "smaller"
        @test difference([0.5, 0.5, NaN, 0.5]) == "not decided"
        @test verdict("larger", "larger") == "confirmed"
        @test verdict("smaller", "larger") == "contradicted"
        @test verdict("no clear difference", "larger") == "not confirmed"
        @test verdict("not decided", "smaller") == "not decided"
        @test endswith(ratio_line("own", :P4, [NaN, 1.3, 1.4, 1.5]),
            "| –, 1.30, 1.40, 1.50 | larger | larger | confirmed |\n")
        @test endswith(ratio_line("common", :P4, [1.0, 1.3, 1.4, 1.5]), "| larger | – | – |\n")
    end

    @testset "The rows of the tables" begin
        # errors `a D⁻²` at the density `D`, thus of order 4, whose ratios are those of the factors
        factors = (P3 = 9.0, P4 = 4.0, P5 = 12.0, P5s = 7.0, P4z = 5.0, P4f = 7.0)
        function run_at(name, ratio, N)
            density = cell_unknowns(name) * N^2 / Float64(ratio)
            error = factors[name] / density^2
            return (; name, ratio, N, steps = steps_of(ratio, N),
                stored = 1, unknowns = 2, density,
                error, last = error, energy = error, drift = error, time_jump = error,
                space_jump = error, status = "complete", iterations = 3, seconds = 4.0)
        end
        text = study_tables(Dict((kind, name) => [run_at(name, ratio, N) for N in sizes]
        for (name, cell) in pairs(STUDY)
        for (kind, ratio, sizes) in (("common", COMMON, cell.common_sizes),
            ("own", cell.own, cell.own_sizes))))
        rows = table_rows(text, RUN_HEADER)
        @test length(rows) == 49
        # the order stands in the row of the finest size of a cell alone
        finest = [i == length(rows) || rows[i][1:2] != rows[i + 1][1:2]
                  for i in eachindex(rows)]
        @test [row[11] for row in rows] == [f ? "4.00" : "–" for f in finest]
        labels = [STUDY[name].label for name in (:P3, :P4, :P5, :P5s, :P4z)]
        ratios = [join(fill(q, 4), ", ") for q in ("0.78", "1.75", "0.58", "1.00", "1.40")]
        found = ["smaller", "larger", "smaller", "no clear difference", "larger"]
        common = [("–", "–"), ("–", "–"), ("smaller", "confirmed"), ("–", "–"), ("–", "–")]
        own = [("–", "–"), ("larger", "confirmed"), ("smaller", "confirmed"),
            ("larger", "not confirmed"), ("–", "–")]
        @test table_rows(text, RATIO_HEADER) ==
              [[kind, labels[i], ratios[i], found[i], stated[i]...]
               for (kind, stated) in (("common", common), ("own", own)) for i in 1:5]
    end

    @testset "A run without an error" begin
        @test outcome(true, 10.0) == "complete" && outcome(true, 10.1) == "lost"
        @test outcome(true, Inf) == outcome(true, NaN) == "lost"
        @test outcome(false, NaN) == outcome(false, 1.0) == "not converged"
        r = study_run(kinks(), :P4f, 7 // 40, 4; max_iterations = 1)
        @test r.status == "not converged" && isnan(r.error)
        run(converged) = (traces = zero(converged), stats = (; converged))
        @test whole_run(run([true, true]), 2) && !whole_run(run([true, false]), 2)
        # a run that stops early after converged steps
        @test !whole_run(run([true, true]), 3)
        # the runs of a study by the kind of the ratio, here of one cell on few cells
        few = (; P4f = merge(STUDY.P4f, (common_sizes = (4,), own_sizes = (4, 6))))
        runs = study_runs(kinks(); study = few)
        @test keys(runs) == Set([("common", :P4f), ("own", :P4f)])
        for (kind, ratio, sizes) in (("common", COMMON, [4]), ("own", 7 // 40, [4, 6]))
            found = runs[kind, :P4f]
            @test [q.N for q in found] == sizes
            @test all(q -> q.ratio == ratio && q.status == "complete" && q.error < 1, found)
        end
        # every run of a study in its order, with a record in place of the solve: each common size
        # once before the timed runs of a cell
        calls = []
        function record(_, name, ratio, N)
            push!(calls, (name, ratio, N))
            return (; name, ratio, N, call = length(calls))
        end
        two = (; P3 = STUDY.P3, P4f = few.P4f)
        runs = study_runs(kinks(); study = two, run = record)
        @test calls == [[(:P3, COMMON, N) for N in (8, 12, 17, 25, 8, 12, 17, 25)];
               [(:P3, 7 // 20, N) for N in (16, 24, 36, 54)];
               [(:P4f, COMMON, N) for N in (4, 4)]; [(:P4f, 7 // 40, N) for N in (4, 6)]]
        # the rows are the later runs
        @test [q.call for q in runs["common", :P3]] == 5:8
        @test [q.call for q in runs["common", :P4f]] == [14]
        for status in ("not converged", "lost")
            row = run_line("own", merge(r, (; status, error = 1.0)), 4.0)
            @test count(" – |", row) == 7 && endswith(row, "| $status |\n")
            @test count('|', row) == count('|', first(split(RUN_HEADER, '\n')))
        end
    end

    @testset "The law of the cells with the pair" begin
        s, N = kinks(), 4
        r = law_run(s, :P4f; N)
        @test length(r.defects) == length(r.controls) == 23
        @test maximum(r.defects) < 1e-7
        @test minimum(r.controls) > 1e-3
        # The control without the residual: a tenth of the largest form `δ₁u δ₂σ - δ₂u δ₁σ` on a
        # face between cells over Δx, relative to the largest form on the time faces over h. The
        # residual has a defect of about 1e-8 beside a control above 1e-3.
        problem = study_problem(s, 7 // 40, N)
        basis = CellBasis(ansatz(cell_method(CELLS.P4f, Float64, N; xspan = (0.0, s.L))), problem)
        y, w = gauss_legendre(16, Float64)
        z = 2 .* y .- 1
        right = first(cell_values(basis, [(τ, 1.0) for τ in z]))
        u(δ) = right * δ.coefficients
        σ(δ) = [one.(z) z (3 .* z .^ 2 .- 1) ./ 2] * δ.space_multipliers
        flux(a, b) = maximum(abs, sum(w .* (u(a) .* σ(b) .- u(b) .* σ(a)); dims = 1))
        δ1, δ2 = r.tangents
        @test r.controls≈[0.1 * flux(δ1[n + 1], δ2[n + 1]) / (s.L / N) /
                          (maximum(abs, time_form(δ1[n], δ2[n])) / timestep(problem))
                          for n in 1:23] rtol=1e-5
        # the defect with the normalisation of the text below the table: the largest residual times
        # h, relative to the largest form on the time faces at the bottom of the slab. The residual
        # does not use the values of its two states, so the tangents stand in for them.
        method = cell_method(CELLS.P4f, Float64, N; xspan = (0.0, s.L))
        residual(n) = multisymplectic_residual(problem, method, δ1[n], δ1[n + 1],
            δ1[n], δ1[n + 1], δ2[n], δ2[n + 1])
        @test r.defects≈[maximum(abs, residual(n)) * timestep(problem) /
                         maximum(abs, time_form(δ1[n], δ2[n])) for n in 1:23] rtol=1e-10
    end

    @testset "The arguments" begin
        message = r"^ArgumentError: the arguments are .* of wave, kinks, law, got"
        for bad in (String[], ["heat"], ["--out"], ["--out", "a"], ["law", "--out", "a"],
            ["law", "law"], ["--out", "a", "law", "heat"])
            @test_throws message arguments(bad)
        end
        # `main` gets no name of a part, so that it runs none where the check is missing
        mktempdir() do dir
            out = joinpath(dir, "a")
            @test_throws message main(["--out", out])
            @test_throws message main(["--out", out, "heat"])
            @test !ispath(out)
            # the files of two parts, with a text in place of the study
            threads = BLAS.get_num_threads()
            paths = try
                # not 1, so that the next test sees whether `main` sets the threads
                BLAS.set_num_threads(2)
                p = main(["--out", out, "law", "wave"]; text = part -> "the part $part\n")
                @test BLAS.get_num_threads() == 1
                p
            finally
                BLAS.set_num_threads(threads)
            end
            @test paths == joinpath.(out, ["cells_law.md", "cells_wave.md"])
            for (path, part) in zip(paths, ("law", "wave"))
                @test startswith(read(path, String), "the part $part\n\nRun on commit `")
            end
        end
        @test arguments(["--out", "a", "law", "wave"]) == ("a", ["law", "wave"])
        assets = joinpath(pkgdir(MultisymplecticIntegrators), "docs", "src", "assets")
        @test arguments(["kinks"]) == (assets, ["kinks"])
        @test arguments(["wave", "law", "kinks"]) == (assets, ["wave", "law", "kinks"])
        @test small(3e-13) == "< 1e-12" && small(2e-12) == "2.00e-12"
        # the columns that can lie at round-off: energy, drift and both jumps, and the defect
        tiny = (;
            name = :P4f, ratio = 7 // 40, N = 4, steps = 24, stored = 24, unknowns = 92,
            density = 2.1e3, error = 0.5, last = 0.25, energy = 3e-13, drift = 3e-13,
            time_jump = 3e-13, space_jump = 3e-13, status = "complete", iterations = 24,
            seconds = 1.5)
        @test run_line("own", tiny, 4.0) ==
              "| own | degree 4, (3, 3), pair `tanh` | 0.175 | 4 | 24 | 24 | 92 | 2.1k | " *
              "5.00e-01 | 2.50e-01 | 4.00 | < 1e-12 | < 1e-12 | < 1e-12 | < 1e-12 | 24 | 1.50 | " *
              "complete |\n"
        # the largest defect and the smallest control of the slabs
        law(defects) = law_line("wave",
            (; name = :P4f, ratio = 7 // 40, N = 9, defects, controls = [6e-3, 5e-3, 7e-3]))
        start = "| wave | degree 4, (3, 3), pair `tanh` | 0.175 | 9 | 3 | "
        @test law([1e-13, 3e-13, 2e-13]) == start * "< 1e-12 | 5.00e-03 |\n"
        @test law([1e-9, 3e-9, 2e-9]) == start * "3.00e-09 | 5.00e-03 |\n"
        @test occursin(
            r"^Run on commit `[^`]+` with Julia \S+ on \S+ with the load \d+\.\n$", stamp())
    end

    @testset "The tables of the manual: $part" for part in ("wave", "kinks")
        s, text = PROBLEMS[Symbol(part)](), manual_table(part)
        rows = table_rows(text, RUN_HEADER)
        @test length(rows) == 49
        # the coarsest size of one cell at both ratios again, but not its drift, iterations and time
        name = part == "wave" ? :P4 : :P4f
        for (kind, ratio, sizes) in (("common", COMMON, STUDY[name].common_sizes),
            ("own", STUDY[name].own, STUDY[name].own_sizes))
            r = study_run(s, name, ratio, first(sizes))
            row = only(filter(
                q -> q[1] == kind && q[2] == STUDY[name].label &&
                     q[4] == string(r.N), rows))
            @test row[end] == r.status == "complete"
            @test row[5:8] == [string(r.steps), string(r.stored), string(r.unknowns),
                @sprintf("%.3g", r.density / 1000) * "k"]
            for (i, x) in ((9, r.error), (10, r.last), (12, r.energy), (14, r.time_jump),
                (15, r.space_jump))
                @test parse(Float64, row[i]) ≈ x rtol = 0.01
            end
        end
        @test length(table_rows(text, RATIO_HEADER)) == 10
    end
    @test length(table_rows(manual_table("law"), LAW_HEADER)) == 12
end
