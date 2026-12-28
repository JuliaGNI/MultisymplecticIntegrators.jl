using LinearAlgebra
using MultisymplecticIntegrators
using SimpleSplines: PeriodicBSplineBasis, UniformMesh, evaluate
using Test

# `scripts/separable_wide_atoms.jl` and the oracles that it includes are no part of the package, so
# they are tested through their file.
include(joinpath(@__DIR__, "..", "..", "scripts", "separable_wide_atoms.jl"))

@testset "Separable wide atoms" begin
    # the testset of the oracles in one and two dimensions, with its bounds and negative controls
    selfcheck_spectral_oracles()

    @testset "The oracle in any dimension: $T, d = $d" for T in (Float32, Float64), d in 1:4
        # A standing wave on unequal sides with unequal grids: each axis has its own part of the
        # frequency.
        sides = ((0.0, 1.0), (0.0, 1.5), (-1.0, 1.0), (0.5, 3.0))[1:d]
        nodes = (4, 6, 8, 10)[1:d]
        lengths = map(s -> s[2] - s[1], sides)
        grids = map((n, s, L) -> s[1] .+ (0:(n - 1)) .* (L / n), nodes, sides, lengths)
        wave = [T(prod(cospi.(2 .* (x .- first.(sides)) ./ lengths)))
                for x in Iterators.product(grids...)]
        ω = sqrt(0.3^2 * sum(L -> (2π / L)^2, lengths) + 0.5^2)
        solve(s; dt = 0.01) = yoshida4_periodic_nd(
            T(s) .* wave, zero(wave), sides, (0.0, 1.0), dt; c = 0.3, m = 0.5)
        # the time error of dt = 0.01 is at most 2e-7; at 1e30 the square of a Float32 overflows
        for scale in (1, 3e-8, 3e8, 1e30)
            ref = solve(scale)
            @test eltype(ref.t) === eltype(ref.u[end]) === eltype(ref.v[end]) === T
            @test ref.u[end] ≈ T(scale * cos(ω)) .* wave rtol = max(1e-6, 100eps(T))
            @test ref.v[end] ≈ T(-scale * ω * sin(ω)) .* wave rtol = max(1e-6, 100eps(T))
        end
        @test all(eltype(x) === T && x ≈ grid for (x, grid) in zip(solve(1).x, grids))
        if T === Float64
            e₁, e₂ = (norm(solve(1; dt).u[end] .- cos(ω) .* wave) for dt in (0.1, 0.05))
            @test 15 < e₁ / e₂ < 17
        end
    end

    @testset "The oracle against the one in two dimensions" begin
        u₀ = [exp(cospi(2x) + sinpi(y)) / 3 for x in (0:11) ./ 12, y in (0:15) ./ 8]
        v₀ = [cospi(2x) * sinpi(y) for x in (0:11) ./ 12, y in (0:15) ./ 8]
        sides = ((0.0, 1.0), (0.0, 2.0))
        # a start other than zero, and a last step that `save_every` does not reach
        time = (0.5, 1.0), 0.05
        a = yoshida4_periodic_2d(u₀, v₀, sides..., time...; c = 0.3, m = 0.5, β = 2.0)
        b = yoshida4_periodic_nd(
            u₀, v₀, sides, time...; c = 0.3, m = 0.5, β = 2.0, save_every = 4)
        @test b.t ≈ [0.5, 0.7, 0.9, 1.0]
        @test length(b.u) == length(b.v) == 4
        for (k, n) in enumerate((1, 5, 9, 11))
            @test b.u[k] ≈ a.u[n] rtol = 1e-13
            @test b.v[k] ≈ a.v[n] rtol = 1e-13
        end
        linear = yoshida4_periodic_nd(u₀, v₀, sides, time...; c = 0.3, m = 0.5)
        @test !isapprox(linear.u[end], a.u[end]; rtol = 0.01)
        # the data are not overwritten
        @test b.u[1] == u₀ && b.v[1] == v₀
    end

    @testset "The refusals of the oracle" begin
        u = ones(4, 4)
        run(u, v = u; sides = ((0, 1), (0, 1)), t = (0, 1),
            dt = 0.5, kw...) = yoshida4_periodic_nd(
            u, v, sides, t, dt; kw...)
        still = run(u; t = (2, 2))
        @test still.t == [2] && still.u == still.v == [u]

        @test_throws r"^DimensionMismatch: u0 and v0 must share size$" run(u, ones(4, 6))
        finite = r"^ArgumentError: u0 and v0 must be finite$"
        times = r"^ArgumentError: timespan .* must be finite in Float64, and dt positive$"
        whole = r"^ArgumentError: timespan .* is not a whole number of steps dt = "
        box = r"^ArgumentError: sides must be finite and increase, got "
        coefficients = r"^ArgumentError: c = .* give no finite coefficients in Float64$"
        for bad in (NaN, Inf, -Inf)
            @test_throws box run(u; sides = ((0, 1), (0, bad)))
            @test_throws box run(u; sides = ((0, 1), (bad, 0)))
            @test_throws coefficients run(u; c = bad)
            @test_throws coefficients run(u; m = bad)
            @test_throws coefficients run(u; β = bad)
            w = copy(u)
            w[2, 3] = bad
            @test_throws finite run(w, u)
            @test_throws finite run(u, w)
            @test_throws times run(u; dt = bad)
            @test_throws times run(u; t = (0, bad))
            @test_throws times run(u; t = (bad, 0))
        end
        for bad in (0, -0.5)
            @test_throws times run(u; dt = bad)
        end
        for bad in ((0, 0), (1, 0))
            @test_throws box run(u; sides = ((0, 1), bad))
        end
        # values that are finite in Float64 and not in the type of the data
        narrow = ones(Float32, 4, 4)
        @test_throws r"^ArgumentError: timespan .* must be finite in Float32, and dt positive$" run(
            narrow; t = (0, 1e39), dt = 1e39)
        @test_throws r"^ArgumentError: c = .* give no finite coefficients in Float32$" run(
            narrow; m = 1e20)
        # grids that overflow or collapse in the data type, even on a zero-length span
        grid_f32 = r"^ArgumentError: sides .* do not give finite, distinct grid nodes in Float32$"
        @test_throws grid_f32 run(narrow; sides = ((0, 1), (0, 1e40)), t = (0, 0))
        @test_throws grid_f32 run(narrow; sides = ((0, 1), (1e10, 1e10 + 1.0)), t = (0, 0))
        # Yoshida-4 substeps that overflow or underflow in the data type
        substeps_f32 = r"^ArgumentError: dt = .* gives unrepresentable Yoshida-4 substeps in Float32$"
        @test_throws substeps_f32 run(narrow; t = (0, 3e38), dt = 3e38, c = 0, m = 0, β = 0)
        @test_throws substeps_f32 run(
            narrow; t = (0, 1e-46), dt = 1e-46, c = 0, m = 0, β = 0)
        @test_throws r"^ArgumentError: dt = .* gives unrepresentable Yoshida-4 substeps in Float64$" run(
            u; t = (0, 1.5e308), dt = 1.5e308, c = 0, m = 0, β = 0)
        # a span that overflows, and more steps than an integer holds
        @test_throws times run(u; t = (-floatmax(), floatmax()), dt = 1.0)
        many = r"^ArgumentError: dt = .* gives too many steps in the timespan "
        for dt in (1e-20, 1e-300, 5e-324), t in ((0, 1), (1, 0))

            @test_throws many run(u; t, dt)
        end
        @test_throws whole run(u; dt = 0.3)
        @test_throws whole run(u; t = (1, 0))
        # the times are read in Float64, where a rounded Float32 step does not divide the span
        @test_throws whole run(narrow; t = (0.0f0, 1.0f0), dt = 0.1f0)
        # spans that a tolerance in absolute numbers takes for no step
        @test_throws whole run(u; t = (0, 1e-13))
        @test_throws whole run(u; t = (1e-13, 0))
        @test_throws r"^ArgumentError: save_every must be ≥ 1$" run(u; save_every = 0)
        for n in (0, 2, 5)
            @test_throws Regex("^ArgumentError: u0 must have an even number of nodes ≥ 4 on " *
                               "each axis, got the size \\(4, $n\\)\$") run(ones(4, n))
        end
        kind = r"^ArgumentError: u0 must be an array of a concrete float type with d ≥ 1 axes$"
        @test_throws kind yoshida4_periodic_nd(fill(1.0), fill(1.0), (), (0, 1), 0.5)
        @test_throws kind run(AbstractFloat[1.0 1.0; 1.0 1.0])
        @test_throws kind run(Real[1.0 1.0; 1.0 1.0])
        @test_throws kind run(Number[1.0 1.0; 1.0 1.0])
        @test_throws kind run(Any[1.0 1.0; 1.0 1.0])
        @test_throws MethodError run(ones(Int, 4, 4))
    end

    @testset "The spaces: $T" for T in (Float32, Float64)
        x = (0:23) ./ 24
        for (space, n) in ((fourier_space(T, 2, 24, 4), 5), (spline_space(T, 2, 24, 4), 4),
            (fixed_atom_space(T, 2, 24, 4), 4))
            @test eltype(space.Q) === eltype(space.K) === T
            @test space.Q' * space.Q ./ 24 ≈ I(n) atol = 100eps(T)
            # a function of the space comes back from its nodal values
            a = space.used .* T[sin(i + 2j) for i in 1:n, j in 1:n]
            @test project(space, nodal(space, a)) ≈ a rtol = 100eps(T)
        end
        @test [unknowns(fourier_space(T, 2, 24, k)) for k in (0, 1, 2, 4, 5)] ==
              [1, 5, 9, 13, 21]
        # a product outside the ball, of two functions that the axes hold, has no part in the space
        outside = T[cospi(4a) * cospi(4b) for a in x, b in x]
        @test norm(project(fourier_space(T, 2, 24, 4), outside)) < 100eps(T)
        @test [unknowns(fourier_space(T, 4, 24, k)) for k in (1, 2)] == [9, 33]
        @test unknowns(spline_space(T, 4, 24, 3)) ==
              unknowns(fixed_atom_space(T, 4, 24, 3)) == 81
        # 5 modes need more than 20 nodes
        @test fourier_space(T, 2, 22, 25) isa ProductSpace{T, 2}
        @test_throws r"^ArgumentError: the cubic term of 5 modes needs more than 20 nodes$" fourier_space(
            T, 2, 20, 25)

        # The energy of the gradient of a product of two sines, (4π² + 16π²) / 4.
        U = T[sinpi(2a) * sinpi(4b) for a in x, b in x]
        for (space, tol) in ((fourier_space(T, 2, 24, 5), 100eps(T)),
            (spline_space(T, 2, 24, 12), 3e-3), (fixed_atom_space(T, 2, 24, 12), 1e-2))
            a = project(space, U)
            @test dot(a, stiffness(space, a)) ≈ 5π^2 rtol = tol
        end
    end

    @testset "The B-splines against SimpleSplines" begin
        basis = PeriodicBSplineBasis(UniformMesh(5, 1.0), 3)
        x = (0:39) ./ 40
        values = [evaluate(basis, j, a) for a in x, j in 1:5]
        Q = spline_space(Float64, 1, 40, 5).Q
        # the same space: the projection onto `Q` leaves the values as they are
        @test Q * (Q' * values) ./ 40 ≈ values rtol = 1e-13
    end

    @testset "The Störmer–Verlet run in closed form: $T" for T in (Float32, Float64)
        # The mode cos 2πx₁ cos 2πx₂ without the cubic term: the rule turns it by the angle with
        # sin(angle / 2) = ωh / 2 in each step.
        x = (0:11) ./ 12
        U = T[cospi(2a) * cospi(2b) for a in x, b in x]
        ω = sqrt(0.3^2 * 8π^2 + 0.5^2)
        angle = 2asin(ω * TIMESTEP / 2)
        run = galerkin_run(
            fourier_space(T, 2, 12, 2), wide_problem(T, 2; β = 0), U, zero(U))
        @test length(run.fields) == length(run.energies) == 16
        @test all(relative_error(run.fields[k + 1], cos(k * angle) .* U) < 200eps(T)
        for k in 0:15)
        @test eltype(run.energies) === T
        # the energy of the mode at the start, ω² / 2 times the mean 1/4 of its square
        @test run.energies[1] ≈ ω^2 / 8 rtol = 100eps(T)
        @test run.converged
        # a run whose cubic term overflows is not finite
        lost = galerkin_run(
            fourier_space(T, 2, 12, 2), wide_problem(T, 2), sqrt(floatmax(T)) .* U, zero(U))
        @test !lost.converged
    end

    @testset "The linear methods converge to the reference" begin
        reference = wide_reference(2)
        solve(space, s) = galerkin_run(
            space, wide_problem(Float64, 2; timestep = TIMESTEP / s),
            reference.u[1], reference.v[1])
        errors(run) = relative_error(last(run.fields), reference.u[end])
        # the error in time of a space that resolves the solution, of order 2
        runs = [solve(fourier_space(Float64, 2, 48, 121), s) for s in (1, 2)]
        @test 3.8 < errors(runs[1]) / errors(runs[2]) < 4.2
        @test 3.5 < drift(runs[1].energies) / drift(runs[2].energies) < 4.5
        for build in (spline_space, fixed_atom_space)
            # twice the cells per axis, with a time error below the error in space
            coarse, fine = (errors(solve(build(Float64, 2, 48, n), 4)) for n in (6, 12))
            @test fine < coarse / 4
        end
    end

    @testset "The fits of the atoms" begin
        x = (0:23) ./ 24
        target, _ = wide_start(2)
        U = atoms_field(target, x, Val(2))
        ansatz = VariationalFTTAnsatz(target, zero(target))
        @test U ≈ [MultisymplecticIntegrators.vftt_field(
                   wide_problem(Float64, 2), ansatz, target, (a, b)) for a in x, b in x]
        # the first start has one atom of amplitude zero, and its fit is a worse one
        single = [1.0; fill(0.5, 4); 0.0; fill(0.5, 4)]
        error, fit, errors = best_atoms(U, x, [single, target .+ 0.03])
        @test error == errors[2] < 1e-6 < 0.1 < errors[1]
        @test atoms_field(fit, x, Val(2)) ≈ U rtol = 1e-6

        # the nine starts of a fit in the table
        run, previous = target .+ 1, target .+ 2
        starts = fit_starts(Xoshiro(1), 2, target, run, previous)
        @test length(starts) == 9 && starts[1:3] == [target, run, previous]
        for q in starts[4:end]
            @test q[[1, 6]] == [0.7, 0.5]
            @test all(0 .≤ q[[2, 3, 7, 8]] .≤ 1) && all(0.2 .≤ q[[4, 5, 9, 10]] .≤ 0.8)
        end
        @test allunique(starts)
    end

    @testset "The two atoms in two dimensions" begin
        reference = wide_reference(2)
        @test reference_error(reference, 2) ≈ 2.4e-8 rtol = 0.1
        # the largest difference counts, also where it is not at the last step
        moved = merge(reference, (; u = [[1.1 .* reference.u[1]]; reference.u[2:end]]))
        @test reference_error(moved, 2) ≈ 0.1 rtol = 1e-6
        @test drift([2.0, 1.0, 2.5]) == 0.5
        r = atoms_row(2, reference)
        @test r.converged
        @test (r.numbers, r.solve) == (10, 10)
        @test r.errors[1] == r.bests[1] == 0
        @test r.errors[end] ≈ 0.1911 atol = 5e-4
        @test r.bests[end] ≈ 0.1726 atol = 5e-4
        @test r.factors ≈ r.errors[2:end] ./ r.bests[2:end]
        @test 1 - 1e-3 < minimum(r.factors) && maximum(r.factors) < 1.2
        @test r.time ≈ 5.1e-4 rtol = 0.1
        # the bound of every sum of two products
        σ = svdvals(reference.u[end])
        @test norm(σ[3:end]) / norm(σ) ≤ r.bests[end]

        # The physical energy at the start and at the last midpoint, from the nodal values of a state
        # `q` with the velocity `q̇` and spectral derivatives. The rule of the ansatz with the 48 nodes
        # of the grid gives the same integrals.
        D, _ = periodic_fourier_diff_matrices(48, (0, 1))
        function physical(q, q̇)
            u = atoms_field(q, reference.x, Val(2))
            v = (atoms_field(q .+ 1e-5 .* q̇, reference.x, Val(2)) .-
                 atoms_field(q .- 1e-5 .* q̇, reference.x, Val(2))) ./ 2e-5
            quadratic = sum(abs2, v) + 0.3^2 * (sum(abs2, D * u) + sum(abs2, u * D')) +
                        0.5^2 * sum(abs2, u)
            return (quadratic / 2 + 0.5 * sum(u .^ 4) / 4) / 48^2
        end
        fine = atoms_run(wide_problem(Float64, 2), 2, reference.x; nq = 48)
        a, b = fine.q[:, end - 1], fine.q[:, end]
        # the error of the difference for `v` is 1e-9
        @test fine.energies[1] ≈ physical(wide_start(2)...) rtol = 1e-8
        @test fine.energies[end] ≈ physical((a .+ b) ./ 2, (b .- a) ./ TIMESTEP) rtol = 1e-8
        # the share of the inertia: two centres of each atom with the speeds 0.2 and 0.15
        @test fine.modified[1] - fine.energies[1] ≈ 1e-4 * (2 * 0.2^2 + 2 * 0.15^2) / 2 rtol = 1e-6
        run = atoms_run(wide_problem(Float64, 2), 2, reference.x)
        @test r.energy ≈ drift(run.energies) && r.modified ≈ drift(run.modified)
        @test r.modified < r.energy
        light = atoms_run(wide_problem(Float64, 2), 2, reference.x; inertia = 0.0)
        @test quoted_error(light, reference) ≈ 0.1913 atol = 1e-4
        @test light.energies == light.modified
        @test_throws r"^the run that the text of the table quotes did not converge$" quoted_error(
            merge(light, (; converged = false)), reference)

        line = table_line(2, r)
        @test startswith(line,
            "| 2 | two moving atoms | 10 | 10 | 0.0000 | 0.1726 | 0.1911 | 1.107 | 1.107 | 0.225 | yes |")
        @test endswith(line, "| converged |\n")
        @test count('|', line) == count('|', split(HEADER, '\n')[1])
        rows = table_rows(2, reference)[2:end]
        for linear in rows
            @test count('|', table_line(2, linear)) == count('|', line)
            @test occursin("| – | converged |", table_line(2, linear))
            @test linear.errors[1] ≈ linear.bests[1] rtol = 1e-12
            @test linear.solve == 0
        end
        @test [linear.numbers for linear in rows] == [9, 13, 9, 16, 9, 16]
        @test [linear.bests[end] for linear in rows] ≈
              [0.5787, 0.5516, 0.5371, 0.5387, 0.4630, 0.5555] atol = 5e-4
        @test [linear.errors[end] for linear in rows] ≈
              [0.5787, 0.5516, 0.5373, 0.5387, 0.4638, 0.5556] atol = 5e-4
        # from dense matrices over all nodes and gradients by differences; a fine run with h/2 in
        # place of h/4 gives 0.8 of these time errors
        @test all(isapprox.([linear.time for linear in rows],
            [6.7e-5, 1.5e-4, 6.1e-5, 2.5e-4, 5.3e-5, 2.5e-4]; rtol = 0.1))
        @test all(isapprox.([linear.energy for linear in rows],
            [1.1e-4, 3.1e-4, 1.1e-4, 4.4e-4, 1.1e-4, 4.4e-4]; rtol = 0.1))

        high = merge(r, (; factors = [1.0, 3.5, 2.0]))
        @test occursin("| 2.000 | 3.500 | 0.030 | no |", table_line(2, high))
        limit = merge(r, (; factors = [3.0, 2.0]))
        @test occursin("| 2.000 | 3.000 | 0.015 | yes |", table_line(2, limit))
        failed = merge(r, (; converged = false))
        @test occursin("| – | – | – | – |", table_line(2, failed))
        @test endswith(table_line(2, failed), "| not converged |\n")
        # one of the two runs of a row is enough to mark it
        good, bad = (merge(run, (; converged)) for converged in (true, false))
        status(a, b) = row("", 10, 10, r.bests, a, b, reference).converged
        @test status(good, good) && !status(good, bad) && !status(bad, good)
    end

    @testset "The two atoms in four dimensions" begin
        reference = wide_reference(4)
        @test reference_error(reference, 4) ≈ 3.8e-7 rtol = 0.1
        run = atoms_run(wide_problem(Float64, 4), 4, reference.x)
        fine = atoms_run(wide_problem(Float64, 4; timestep = TIMESTEP / 4), 4, reference.x)
        @test run.converged && fine.converged
        @test relative_error(run.fields[end], reference.u[end]) ≈ 0.4520 atol = 5e-4
        @test relative_error(fine.fields[end], run.fields[end]) ≈ 1.4e-3 rtol = 0.1
        @test drift(run.energies) ≈ 2.2e-2 rtol = 0.1
        @test drift(run.modified) ≈ 1.1e-3 rtol = 0.1
        light = atoms_run(wide_problem(Float64, 4), 4, reference.x; inertia = 0.0)
        @test quoted_error(light, reference) ≈ 0.4624 atol = 1e-4
        q₀ = first(wide_start(4))
        starts = fit_starts(Xoshiro(20261226), 4, q₀, run.q[:, end], q₀)
        @test length(starts) == 9
        best, = best_atoms(reference.u[end], reference.x, starts)
        @test best ≈ 0.3818 atol = 5e-4

        rows = linear_rows(4, reference)
        @test [r.numbers for r in rows] == [9, 33, 16, 81, 16, 81]
        @test all(r -> r.solve == 0 && r.converged, rows)
        @test [r.errors[1] for r in rows] ≈
              [0.9870, 0.8944, 0.9866, 0.8013, 0.9875, 0.7449] atol = 5e-4
        @test [r.bests[end] for r in rows] ≈
              [0.9630, 0.8773, 0.9534, 0.7218, 0.9546, 0.6457] atol = 5e-4
        @test [r.errors[end] for r in rows] ≈
              [0.9630, 0.8773, 0.9534, 0.7220, 0.9546, 0.6472] atol = 5e-4
        @test all(r -> all(0.999 .< r.factors .< 1.01), rows)
        @test all(isapprox.([r.time for r in rows],
            [4.4e-5, 8.8e-5, 8.8e-5, 1.4e-4, 8.9e-5, 1.2e-4]; rtol = 0.1))
        @test all(isapprox.([r.energy for r in rows],
            [8.2e-5, 1.5e-4, 1.7e-4, 1.2e-4, 1.7e-4, 1.2e-4]; rtol = 0.1))
    end

    @testset "The arguments and the text of the script" begin
        @test output_directory(["--out", "a"]) == "a"
        @test endswith(output_directory(String[]), joinpath("docs", "src", "assets"))
        refusal = r"^ArgumentError: the arguments are nothing or --out <dir>, got "
        for args in (["--out"], ["a", "b"], ["--out", "a", "b"])
            @test_throws refusal output_directory(args)
        end
        @test_throws refusal main(["--out"])
        text = conditions(
            Dict(2 => 1.5e-8, 4 => 2.5e-7), Dict(2 => 0.12, 4 => 0.34), "The stamp.")
        @test occursin("at most 1.5e-08 (`d = 2`) and 2.5e-07 (`d = 4`)", text)
        @test occursin("at `T` is 0.1200 (`d = 2`) and 0.3400 (`d = 4`)", text)
        @test endswith(text, "\nThe stamp.\n")

        # the problem, the data and the parameters, in the words of the text on one line
        words = replace(text, r"\s+" => " ")
        for part in ("the periodic box `[0, 1]^d` with `c = 0.3`, `m = 0.5` and `β = 0.5`",
            "`T = 0.225` with the step `h = 0.015`",
            "the cases `sep-2d-vftt-w1` and `sep-4d-vftt-w1`",
            "The first has the amplitude `a = 0.7`, and on each axis the width `w = 0.35` and " *
            "the centre `s = 0.3`, which starts with the velocity 0.2",
            "for the second they are 0.5, 0.36, 0.7 and -0.15",
            "error of 9 fits at each time", "and 6 random states",
            "`nq = 16` nodes per axis and the inertia `1e-4`")
            @test occursin(part, words)
        end
        # the cases of the text have the parameters of the runs
        @test NQ == 16 && INERTIA == 1e-4
        # one atom as the text writes it
        x = (0:7) ./ 8
        a, s, w = 0.7, 0.3, 0.35
        @test atoms_field([a, s, s, w, w], x, Val(2)) ≈
              [a * exp(-(sinpi(y - s)^2 + sinpi(z - s)^2) / w^2) for y in x, z in x]
    end
end
