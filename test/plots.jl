using CairoMakie
using MultisymplecticIntegrators
using Test

using GeometricBase: ntime

# The stubs live in the package's `Diagnostics` submodule, so the methods the extension adds are
# reached the way a caller reaches them: `plot_solution` and `plot_energy_error` are names
# `GeometricProblems` exports too.
import MultisymplecticIntegrators.Diagnostics as Diagnostics

include("helpers/testsetup.jl")

# Zero-based AbstractVector fixture to pin offset-axis normalisation in plot recipes.
struct ZeroBasedPlotVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedPlotVec) = size(v.data)
Base.axes(v::ZeroBasedPlotVec) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedPlotVec, i::Int) = v.data[i + 1]

# Five steps of the wave equation. Loading CairoMakie above is what activates the `Makie` weak
# dependency, and with it the extension: the stub alone has no method.
function five_step_wave()
    problem = Wave.problem(timespan = (0.0, 0.25), timestep = 0.05, xstep = 0.05)
    ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 20), xspan = (0.0, 1.0), n = 3)
    method = SpaceTimeGalerkin(ansatz, CoefficientRestriction())
    return problem, method, integrate(problem, method)
end

@testset "Plotting" begin
    problem, method, result = five_step_wave()
    err = energy_error(problem, method, result.traces)
    times = [result.solution.t[n] for n in 1:length(err)]
    directory = mktempdir()

    try
        @testset "P1 the three figures are drawn" begin
            solution_path = joinpath(directory, "solution.pdf")
            figure = Diagnostics.plot_solution(problem, result;
                path = solution_path, title = "Wave")
            @test figure isa Figure
            @test isfile(solution_path)
            @test filesize(solution_path) > 0

            energy_path = joinpath(directory, "energy.pdf")
            energy = Diagnostics.plot_energy_error([times, times], [err, 2 .* err];
                labels = ["h = 0.05", "2 h"], path = energy_path, title = "Energy error")
            @test energy isa Figure
            @test isfile(energy_path)
            @test filesize(energy_path) > 0

            animation_path = joinpath(directory, "solution.mp4")
            animation = Diagnostics.animate_solution(problem, result; path = animation_path)
            @test animation isa Figure
            @test isfile(animation_path)
            @test filesize(animation_path) > 0
        end

        @testset "P1 the space-time plot puts space across and time up" begin
            # Makie lays the first dimension of a heatmap's matrix along the first interval, the
            # `x` axis. The run has six stored times and 21 grid points, so a field drawn without
            # its transpose would show here as a 6 × 21 matrix.
            nx = length(MultisymplecticIntegrators.xgrid(problem))
            nt = ntime(result.solution) + 1
            @test nt != nx
            figure = Diagnostics.plot_solution(problem, result)
            heatmaps = [plot for ax in figure.content if ax isa Axis
                        for plot in ax.scene.plots if plot isa Heatmap]
            @test size(only(heatmaps)[3][]) == (nx, nt)
        end

        @testset "P1 one theme, read by every figure" begin
            @test Diagnostics.plot_theme() isa Theme
            @test Diagnostics.plot_theme().fontsize[] == 18
            @test Diagnostics.plot_theme().Axis.xlabelsize[] == 22
            @test Diagnostics.plot_theme().Lines.linewidth[] == 2

            # The figure carries the theme's sizes, not Makie's defaults: a method that drew
            # without applying it would show the defaults on its axes and its lines.
            figure = Diagnostics.plot_solution(problem, result)
            axes = filter(x -> x isa Axis, figure.content)
            @test !isempty(axes)
            @test all(ax -> ax.xlabelsize[] == 22, axes)
            @test all(ax -> ax.ylabelsize[] == 22, axes)
            @test all(ax -> ax.xticklabelsize[] == 16, axes)
            @test all(ax -> ax.titlesize[] == 20, axes)

            # The heading's weight is the theme's and not a literal of the method: a title is bold
            # because the theme says so.
            @test Diagnostics.plot_theme().Label.font[] == :bold
            titled = Diagnostics.plot_solution(problem, result; title = "Wave")
            headings = filter(x -> x isa Label, titled.content)
            @test length(headings) == 1
            @test only(headings).font[] == Diagnostics.plot_theme().Label.font[]
            @test only(headings).fontsize[] == 18

            # Two energy series take their colours from the theme's cycle, in its order, and their
            # width from the theme as well.
            energy = Diagnostics.plot_energy_error(times, [err, err]; labels = ["a", "b"])
            energy_axes = filter(x -> x isa Axis, energy.content)
            @test length(energy_axes) == 1
            palette = Diagnostics.plot_theme().palette.color[]
            colours = [plot.color[] for plot in energy_axes[1].scene.plots]
            @test colours == palette[1:2]
            @test all(plot -> plot.linewidth[] == 2, energy_axes[1].scene.plots)
        end

        @testset "P1 a figure from an archive" begin
            # The renderer reads plain vectors out of an archive, not a solution object, so the
            # drawing is reachable without a run. This is the shape `scripts/archives.jl` writes.
            nx = length(MultisymplecticIntegrators.xgrid(problem))
            steps = ntime(result.solution)
            archive = Dict{String, Any}(
                "kind" => "solution",
                "stem" => "wave-spline-h0.05",
                "label" => "spline, h = 0.05",
                "problem_label" => "Wave",
                "timestep" => 0.05,
                "t" => [result.solution.t[n] for n in 0:steps],
                "x" => collect(MultisymplecticIntegrators.xgrid(problem)),
                "u" => [[result.solution.u[n][j]
                         for n in 0:steps, j in 1:nx]])
            path = joinpath(directory, "archive-solution.pdf")
            figure = Diagnostics.plot_solution(archive; path = path)
            @test figure isa Figure
            @test isfile(path) && filesize(path) > 0
            # No `title` keyword, so the heading is the archive's own and names the run: this is
            # the one title rule, and an empty string is what draws none.
            headings = filter(x -> x isa Label, figure.content)
            @test length(headings) == 1
            @test occursin(archive["label"], only(headings).text[])
            @test isempty(filter(x -> x isa Label,
                Diagnostics.plot_solution(archive; title = "").content))

            energy_archive = Dict{String, Any}(
                "kind" => "energy",
                "stem" => "wave-spline-energy",
                "title" => "Energy error against time",
                "t" => times,
                "labels" => ["h = 0.05"],
                "errors" => [err])
            energy_path = joinpath(directory, "archive-energy.pdf")
            drawn = Diagnostics.plot_energy_error(energy_archive; path = energy_path)
            @test drawn isa Figure
            @test isfile(energy_path) && filesize(energy_path) > 0

            # `title = ""` draws no heading in the archive form as well: the archive's own title is
            # used only where no title is given.
            @test isempty(filter(x -> x isa Label,
                Diagnostics.plot_energy_error(energy_archive; title = "").content))
        end

        @testset "P1 the animation's title" begin
            # `title = nothing` is the default, as in `plot_solution` and `plot_energy_error`, and
            # draws no heading before the time of a frame; an empty string draws none either. After
            # `record` returns, the axis title is the last frame's.
            last_time = "t = $(result.solution.t[ntime(result.solution)])"
            frame_title(animation) = only(filter(x -> x isa Axis, animation.content)).title[]
            path = joinpath(directory, "titled.mp4")

            untitled = [Diagnostics.animate_solution(problem, result; path = path),
                Diagnostics.animate_solution(problem, result; path = path, title = nothing),
                Diagnostics.animate_solution(problem, result; path = path, title = "")]
            @test all(animation -> frame_title(animation) == last_time, untitled)

            titled = Diagnostics.animate_solution(problem, result; path = path, title = "Wave")
            @test frame_title(titled) == "Wave, $(last_time)"
            @test all(animation -> isempty(filter(x -> x isa Label, animation.content)),
                [untitled; titled])
        end

        @testset "P1 the archive's kind picks the figure" begin
            # The renderer's one decision: which figure an archive earns. A kind this module cannot
            # draw is refused rather than drawn from the keys of another kind, because a figure
            # made from the wrong vectors looks like a result.
            nx = length(MultisymplecticIntegrators.xgrid(problem))
            steps = ntime(result.solution)
            archive = Dict{String, Any}(
                "kind" => "solution", "stem" => "wave-spline-h0.05",
                "t" => [result.solution.t[n] for n in 0:steps],
                "x" => collect(MultisymplecticIntegrators.xgrid(problem)),
                "u" => [[result.solution.u[n][j] for n in 0:steps, j in 1:nx]])
            energy_archive = Dict{String, Any}(
                "kind" => "energy", "stem" => "wave-spline-energy",
                "t" => times, "labels" => ["h = 0.05"], "errors" => [err])

            solution_drawn = Diagnostics.figures(archive)
            @test solution_drawn isa Figure
            # a space-time figure: no logarithmic axis anywhere in it
            @test !any(ax -> ax isa Axis && ax.yscale[] === log10, solution_drawn.content)

            energy_drawn = Diagnostics.figures(energy_archive)
            @test energy_drawn isa Figure
            # the energy figure's one axis is logarithmic, which is what distinguishes it
            @test any(ax -> ax isa Axis && ax.yscale[] === log10, energy_drawn.content)

            @test_throws ArgumentError Diagnostics.figures(
                Dict{String, Any}("kind" => "phase-portrait", "stem" => "x"))
            @test_throws ArgumentError Diagnostics.figures(Dict{String, Any}("stem" => "x"))
            # A kind this module draws, in an archive that holds none of its data: the figure is
            # refused by the key it lacks rather than drawn from nothing.
            @test_throws KeyError Diagnostics.figures(Dict{String, Any}("kind" => "solution"))
        end

        @testset "P1 a series with nothing to draw" begin
            # The first energy error is zero and a logarithmic axis cannot take it, so the point is
            # dropped from the time vector too; a series of nothing but zeros is left out rather
            # than drawn empty, and the legend names the series the axis carries and no other.
            figure = Diagnostics.plot_energy_error(times, [err, zeros(length(err))];
                labels = ["a", "zero"])
            axes = filter(x -> x isa Axis, figure.content)
            @test length(axes[1].scene.plots) == 1
            @test length(filter(x -> x isa Legend, figure.content)) == 1

            nothing_drawn = Diagnostics.plot_energy_error(times, [zeros(length(err))];
                labels = ["zero"])
            @test isempty(filter(x -> x isa Axis, nothing_drawn.content)[1].scene.plots)
            @test isempty(filter(x -> x isa Legend, nothing_drawn.content))

            @test_throws ArgumentError Diagnostics.plot_energy_error(times, [err];
                labels = ["one", "two"])
        end

        @testset "P1 error against cost and against time" begin
            # The data of the two comparison panels, from three archives of two methods: one series
            # per method, of the error of a run's last stored step against its cost on one panel and
            # against its measured wall time on the other. The cost and the time are never
            # exchanged, which is why the two are read back separately here.
            #
            # The figure itself is `scripts/figures.jl`'s and is asserted nowhere: a pixel, a font
            # or an axis label is a defect of a machine and not of the package.
            archives = [
                Dict{String, Any}("stem" => "wave-box-h0.2", "method" => "box",
                    "error" => [0.2, 0.03], "cost" => [66.0, 66.0], "wall_time" => 0.25),
                Dict{String, Any}("stem" => "wave-spline-h0.1", "method" => "spline",
                    "error" => [0.4, 0.02, 0.004], "cost" => [180.0, 180.0, 180.0],
                    "wall_time" => 1.5),
                Dict{String, Any}("stem" => "wave-spline-h0.05", "method" => "spline",
                    "error" => [0.4, 0.01, 0.001], "cost" => [360.0, 360.0, 360.0],
                    "wall_time" => 6.0)]
            panels = benchmark_panels(archives)
            @test length(panels.cost) == 2
            @test length(panels.time) == 2
            @test [series.label for series in panels.cost] == ["box", "spline"]
            @test [series.label for series in panels.time] == ["box", "spline"]
            @test panels.cost[1].x == [66.0]
            @test panels.cost[2].x == [360.0, 180.0]
            @test panels.time[1].x == [0.25]
            @test panels.time[2].x == [6.0, 1.5]
            # The error of the last stored step. A series keeps the order the archives are read in,
            # which is the stems' string order: `wave-spline-h0.05` sorts before `wave-spline-h0.1`,
            # so the finer row of the spline method comes first.
            @test panels.cost[1].y == [0.03]
            @test panels.cost[2].y == [0.001, 0.004]
            @test panels.time[1].y == [0.03]
            @test panels.time[2].y == [0.001, 0.004]

            # A run whose error is not finite has no point on a logarithmic axis: it is left out of
            # both series rather than drawn as a gap, and it does not stop the panels being drawn.
            # The tables carry it, with the status that says why it has no error.
            unfinite = vcat(archives,
                [Dict{String, Any}("stem" => "wave-box-h0.1", "method" => "box",
                    "error" => [NaN], "cost" => [132.0], "wall_time" => 0.5)])
            drawn = benchmark_panels(unfinite)
            @test [series.label for series in drawn.cost] == ["box", "spline"]
            @test drawn.cost[1].x == [66.0]
            @test drawn.cost[1].y == [0.03]
            @test drawn.time[1].x == [0.25]
            @test all(series -> all(isfinite, series.y), drawn.cost)
            @test all(series -> all(isfinite, series.y), drawn.time)
        end

        @testset "Diagnostics plotting exports stay inside submodule" begin
            new_plots = (:plot_pareto_frontier, :plot_conditioning_history,
                :plot_singular_spectrum, :plot_vlasov_diagnostics,
                :plot_symplecticity_audit)
            top_exports = names(MultisymplecticIntegrators)
            diag_exports = names(Diagnostics)
            for sym in new_plots
                @test !(sym in top_exports)
                @test sym in diag_exports
            end
        end

        @testset "five new Diagnostics recipes render, save PDF, and enforce PLOT_THEME" begin
            function assert_theme_compliant(fig::Figure; expected_axes::Int, titled::Bool)
                axes = filter(x -> x isa Axis, fig.content)
                @test length(axes) == expected_axes
                @test all(ax -> ax.xlabelsize[] == 22, axes)
                @test all(ax -> ax.ylabelsize[] == 22, axes)
                @test all(ax -> ax.xticklabelsize[] == 16, axes)
                @test all(ax -> ax.yticklabelsize[] == 16, axes)
                @test all(ax -> ax.titlesize[] == 20, axes)
                headings = filter(x -> x isa Label, fig.content)
                if titled
                    @test length(headings) == 1
                    @test only(headings).font[] == Diagnostics.plot_theme().Label.font[]
                    @test only(headings).fontsize[] == 18
                else
                    @test isempty(headings)
                end
                palette = Diagnostics.plot_theme().palette.color[]
                for ax in axes
                    for (idx, plt) in enumerate(ax.scene.plots)
                        @test plt.color[] == palette[mod1(idx, length(palette))]
                        if plt isa Lines
                            @test plt.linewidth[] == 2
                        elseif plt isa Scatter
                            @test all(==(10), plt.markersize[])
                        end
                    end
                end
            end

            # 1. plot_pareto_frontier (1, 2, and 3 panels)
            dofs = [[16, 32, 64], [12, 24, 48]]
            errs = [[2e-2, 5e-3, 8e-4], [1e-2, 2e-3, 3e-4]]
            conds = [[10.0, 25.0, 60.0], [8.0, 15.0, 30.0]]
            dEs = [[1e-4, 2e-5, 3e-6], [5e-5, 1e-5, 1e-6]]
            p_path = joinpath(directory, "pareto.pdf")
            fig_p3 = Diagnostics.plot_pareto_frontier(dofs, errs;
                labels = ["spline", "nonlinear"], cond_M = conds, rel_dE = dEs,
                path = p_path, title = "Pareto")
            @test fig_p3 isa Figure && isfile(p_path) && filesize(p_path) > 0
            assert_theme_compliant(fig_p3; expected_axes = 3, titled = true)
            fig_p1 = Diagnostics.plot_pareto_frontier(dofs, errs; labels = [
                "spline", "nonlinear"])
            assert_theme_compliant(fig_p1; expected_axes = 1, titled = false)
            fig_p2 = Diagnostics.plot_pareto_frontier(dofs, errs; cond_M = conds)
            assert_theme_compliant(fig_p2; expected_axes = 2, titled = false)

            # 2. plot_conditioning_history (1, 2, and 3 panels)
            ts = [0.0, 0.25, 0.5, 0.75, 1.0]
            c_hist = [[10.0, 12.0, 15.0, 14.0, 18.0], [5.0, 6.0, 5.5, 7.0, 6.5]]
            s_hist = [[0.2, 0.18, 0.15, 0.16, 0.12], [0.4, 0.35, 0.38, 0.3, 0.32]]
            r_hist = [[1e-4, 2e-4, 1.5e-4, 3e-4, 2e-4], [5e-5, 4e-5, 6e-5, 5e-5, 7e-5]]
            c_path = joinpath(directory, "conditioning.pdf")
            fig_c3 = Diagnostics.plot_conditioning_history(ts, c_hist;
                labels = ["a", "b"], smin_M = s_hist, R_perp = r_hist,
                path = c_path, title = "Conditioning")
            @test fig_c3 isa Figure && isfile(c_path) && filesize(c_path) > 0
            assert_theme_compliant(fig_c3; expected_axes = 3, titled = true)
            fig_c1 = Diagnostics.plot_conditioning_history(ts, c_hist)
            assert_theme_compliant(fig_c1; expected_axes = 1, titled = false)

            # 3. plot_singular_spectrum (normalized = true and false)
            specs = [[10.0, 4.0, 1.0, 0.2, 1e-3], [8.0, 3.0, 0.5, 1e-2, 1e-5]]
            s_path = joinpath(directory, "spectrum.pdf")
            fig_s = Diagnostics.plot_singular_spectrum(specs;
                labels = ["full", "reduced"], normalized = true, path = s_path, title = "Spectrum")
            @test fig_s isa Figure && isfile(s_path) && filesize(s_path) > 0
            assert_theme_compliant(fig_s; expected_axes = 1, titled = true)
            ax_norm = only(filter(x -> x isa Axis, fig_s.content))
            fig_s_raw = Diagnostics.plot_singular_spectrum(specs; normalized = false)
            assert_theme_compliant(fig_s_raw; expected_axes = 1, titled = false)
            ax_raw = only(filter(x -> x isa Axis, fig_s_raw.content))
            @test ax_norm.ylabel[] != ax_raw.ylabel[]
            @test isapprox(ax_norm.scene.plots[1][1][][1][2], 1.0; rtol = 16 * eps(Float64))
            @test isapprox(ax_raw.scene.plots[1][1][][1][2], 10.0; rtol = 16 * eps(Float64))

            # 4. plot_vlasov_diagnostics (1 and 3 panels)
            e_vl = [[1e-12, 2e-12, 1.5e-12, 3e-12, 2.5e-12], [1e-6, 2e-6, 3e-6, 4e-6, 5e-6]]
            g_vl = [
                [1e-14, 1.2e-14, 1.1e-14, 1.3e-14, 1.2e-14], [
                    1e-8, 2e-8, 1.5e-8, 3e-8, 2e-8]]
            x_vl = [
                [1e-10, 1.5e-10, 1.2e-10, 1.8e-10, 1.4e-10], [
                    1e-5, 2e-5, 2.5e-5, 3e-5, 3.5e-5]]
            v_path = joinpath(directory, "vlasov.pdf")
            fig_v3 = Diagnostics.plot_vlasov_diagnostics(ts, e_vl;
                labels = ["variational", "midpoint"], gauss_err = g_vl, extra_invariant = x_vl,
                extra_label = "|ΔP|", path = v_path, title = "Vlasov")
            @test fig_v3 isa Figure && isfile(v_path) && filesize(v_path) > 0
            assert_theme_compliant(fig_v3; expected_axes = 3, titled = true)
            fig_v1 = Diagnostics.plot_vlasov_diagnostics(ts, e_vl)
            assert_theme_compliant(fig_v1; expected_axes = 1, titled = false)

            # 5. plot_symplecticity_audit (1 and 2 panels, scatter on log10)
            m_labels = ["Verlet", "Gauss4", "Euler"]
            defects = [1e-14, 3e-15, 2e-2]
            det_errs = [2e-15, 1e-15, 4e-2]
            symp_path = joinpath(directory, "symplecticity.pdf")
            fig_symp2 = Diagnostics.plot_symplecticity_audit(m_labels, defects;
                det_err = det_errs, path = symp_path, title = "Symplecticity")
            @test fig_symp2 isa Figure && isfile(symp_path) && filesize(symp_path) > 0
            assert_theme_compliant(fig_symp2; expected_axes = 2, titled = true)
            symp_axes = filter(x -> x isa Axis, fig_symp2.content)
            @test all(ax -> ax.yscale[] === log10, symp_axes)
            @test all(ax -> all(p -> p isa Scatter, ax.scene.plots), symp_axes)
            fig_symp1 = Diagnostics.plot_symplecticity_audit(m_labels, defects)
            assert_theme_compliant(fig_symp1; expected_axes = 1, titled = false)
        end

        @testset "Diagnostics.figures dispatches all seven archive kinds and refuses invalid ones" begin
            archives = [
                ("pareto",
                    Dict{String, Any}(
                        "kind" => "pareto", "title" => "Pareto archive",
                        "dofs" => [[16, 32]], "errors" => [[1e-2, 1e-3]],
                        "labels" => ["m1"], "cond_M" => [[10.0, 20.0]], "rel_dE" =>
                            [[1e-5, 2e-6]]),
                    3),
                ("conditioning",
                    Dict{String, Any}(
                        "kind" => "conditioning", "title" => "Cond archive",
                        "t" => [0.0, 0.5, 1.0], "cond_M" => [[10.0, 12.0, 11.0]],
                        "smin_M" => [[0.2, 0.18, 0.19]], "R_perp" => [[1e-4, 2e-4, 1.5e-4]],
                        "labels" => ["m1"]),
                    3),
                ("spectrum",
                    Dict{String, Any}(
                        "kind" => "spectrum", "title" => "Spec archive",
                        "spectra" => [[10.0, 2.0, 0.5]], "labels" => ["m1"]),
                    1),
                ("vlasov",
                    Dict{String, Any}(
                        "kind" => "vlasov", "title" => "Vlasov archive",
                        "t" => [0.0, 0.5, 1.0], "energy_err" => [[1e-12, 2e-12, 1.5e-12]],
                        "gauss_err" => [[1e-14, 1e-14, 1e-14]],
                        "extra_invariant" => [[1e-10, 2e-10, 1e-10]], "labels" => ["m1"]),
                    3),
                ("symplecticity",
                    Dict{String, Any}(
                        "kind" => "symplecticity", "title" => "Symp archive",
                        "labels" => ["Verlet", "Euler"], "defects" => [1e-14, 1e-2],
                        "det_err" => [1e-15, 2e-2]),
                    2)
            ]

            for (kind, arch, n_axes) in archives
                fig = Diagnostics.figures(arch)
                @test fig isa Figure
                @test length(filter(x -> x isa Axis, fig.content)) == n_axes
                @test length(filter(x -> x isa Label, fig.content)) == 1
                @test_throws r"^KeyError: key \"(dofs|t|spectra|labels)\" not found$" Diagnostics.figures(
                    Dict{String, Any}("kind" => kind))
            end

            # Spectrum archive honours "normalized" => false
            fig_spec_raw = Diagnostics.figures(Dict{String, Any}(
                "kind" => "spectrum", "spectra" => [[10.0, 2.0, 0.5]],
                "normalized" => false))
            ax_spec_raw = only(filter(x -> x isa Axis, fig_spec_raw.content))
            @test ax_spec_raw.ylabel[] == "σᵢ"
            @test isapprox(ax_spec_raw.scene.plots[1][1][][1][2], 10.0;
                rtol = 16 * eps(Float64))

            # Unknown and missing kinds
            @test_throws r"^ArgumentError: the archive has no \"kind\"" Diagnostics.figures(
                Dict{String, Any}("stem" => "x"))
            @test_throws r"^ArgumentError: the archive has kind \"phase-portrait\"" Diagnostics.figures(
                Dict{String, Any}("kind" => "phase-portrait"))
            @test_throws r"^ArgumentError: the archive has kind \"nothing\"" Diagnostics.figures(
                Dict{String, Any}("kind" => nothing))
            @test_throws r"^ArgumentError: the archive has kind \"42\"" Diagnostics.figures(
                Dict{String, Any}("kind" => 42))
        end

        @testset "log-axis zero/negative/NaN dropping and empty-axis legend omission" begin
            # Mixed valid and invalid points drop invalid values cleanly; all-zero omits Legend
            fig_p_mix = Diagnostics.plot_pareto_frontier(
                [[0, 16, 32, -4]], [[1e-2, 0.0, 1e-3, NaN]]; labels = ["mix"])
            ax_p_mix = only(filter(x -> x isa Axis, fig_p_mix.content))
            @test length(ax_p_mix.scene.plots) == 1
            plt_p_mix = only(ax_p_mix.scene.plots)
            @test plt_p_mix isa Scatter
            @test length(plt_p_mix[1][]) == 1
            @test isapprox(plt_p_mix[1][][1][1], 32.0; rtol = 16 * eps(Float32))
            @test isapprox(plt_p_mix[1][][1][2], 1e-3; rtol = 16 * eps(Float32))
            @test length(filter(x -> x isa Legend, fig_p_mix.content)) == 1
            fig_p_badx = Diagnostics.plot_pareto_frontier(
                [[0, -4, NaN]], [[1e-2, 1e-3, 1e-4]]; labels = ["badx"])
            @test isempty(only(filter(x -> x isa Axis, fig_p_badx.content)).scene.plots)
            @test isempty(filter(x -> x isa Legend, fig_p_badx.content))
            fig_p_zero = Diagnostics.plot_pareto_frontier(
                [[16, 32]], [[0.0, NaN]]; labels = ["zero"],
                cond_M = [[0.0, -1.0]], rel_dE = [[0.0, 0.0]])
            @test all(ax -> isempty(ax.scene.plots), filter(x -> x isa Axis, fig_p_zero.content))
            @test isempty(filter(x -> x isa Legend, fig_p_zero.content))

            fig_c_mix = Diagnostics.plot_conditioning_history(
                [0.0, 0.5, 1.0], [[0.0, 10.0, NaN]]; labels = ["mix"])
            @test length(only(filter(x -> x isa Axis, fig_c_mix.content)).scene.plots) == 1
            fig_c_zero = Diagnostics.plot_conditioning_history(
                [0.0, 0.5], [[0.0, -1.0]]; labels = ["zero"],
                smin_M = [[0.0, NaN]], R_perp = [[0.0, 0.0]])
            @test all(ax -> isempty(ax.scene.plots), filter(x -> x isa Axis, fig_c_zero.content))
            @test isempty(filter(x -> x isa Legend, fig_c_zero.content))

            fig_s_mix = Diagnostics.plot_singular_spectrum([[10.0, 0.0, -1.0, NaN, 2.0]]; labels = ["mix"])
            @test length(only(filter(x -> x isa Axis, fig_s_mix.content)).scene.plots) == 1
            fig_s_zero = Diagnostics.plot_singular_spectrum([[0.0, -1.0, NaN]]; labels = ["zero"])
            @test isempty(only(filter(x -> x isa Axis, fig_s_zero.content)).scene.plots)
            @test isempty(filter(x -> x isa Legend, fig_s_zero.content))

            fig_v_mix = Diagnostics.plot_vlasov_diagnostics(
                [0.0, 0.5, 1.0], [[0.0, 1e-6, NaN]]; labels = ["mix"])
            @test length(only(filter(x -> x isa Axis, fig_v_mix.content)).scene.plots) == 1
            fig_v_zero = Diagnostics.plot_vlasov_diagnostics(
                [0.0, 0.5], [[0.0, 0.0]]; labels = ["zero"],
                gauss_err = [[0.0, NaN]], extra_invariant = [[-1.0, 0.0]])
            @test all(ax -> isempty(ax.scene.plots), filter(x -> x isa Axis, fig_v_zero.content))
            @test isempty(filter(x -> x isa Legend, fig_v_zero.content))

            fig_symp_mix = Diagnostics.plot_symplecticity_audit(
                ["a", "b", "c"], [0.0, 1e-12, NaN])
            @test length(only(filter(x -> x isa Axis, fig_symp_mix.content)).scene.plots) ==
                  1
            fig_symp_zero = Diagnostics.plot_symplecticity_audit(
                ["a", "b"], [0.0, -1.0]; det_err = [0.0, NaN])
            @test all(ax -> isempty(ax.scene.plots), filter(x -> x isa Axis, fig_symp_zero.content))
            @test isempty(filter(x -> x isa Legend, fig_symp_zero.content))
        end

        @testset "a run keeps its palette colour across panels and plot types" begin
            palette = Diagnostics.plot_theme().palette.color[]
            colour_of(plt) = findfirst(==(plt.color[]), palette)
            plot_axes(fig) = filter(x -> x isa Axis, fig.content)

            # Run 1 has nothing to draw in the second panel; run 2 keeps colour 2 there.
            fig_c = Diagnostics.plot_conditioning_history([0.0, 1.0],
                [[10.0, 20.0], [30.0, 40.0]]; labels = ["one", "two"],
                smin_M = [[0.0, 0.0], [0.2, 0.3]])
            ax_c = plot_axes(fig_c)
            @test [colour_of(p) for p in ax_c[1].scene.plots] == [1, 2]
            @test [colour_of(p) for p in ax_c[2].scene.plots] == [2]

            # A line and a single point in one panel take the colours of their runs.
            fig_p = Diagnostics.plot_pareto_frontier([[16, 32], [16, 32]],
                [[1e-2, 1e-3], [0.0, 1e-3]]; labels = ["A", "B"])
            plts_p = only(plot_axes(fig_p)).scene.plots
            @test plts_p[1] isa Lines && plts_p[2] isa Scatter
            @test [colour_of(p) for p in plts_p] == [1, 2]

            fig_s = Diagnostics.plot_singular_spectrum([[1.0, 0.1], [1.0], [1.0, 0.5]])
            plts_s = only(plot_axes(fig_s)).scene.plots
            @test [colour_of(p) for p in plts_s] == [1, 2, 3]

            # Normalisation that underflows a positive value to zero leaves one point, drawn as
            # a point; without normalisation both points stay.
            fig_n = Diagnostics.plot_singular_spectrum([[1e300, 1e-300]])
            plt_n = only(only(plot_axes(fig_n)).scene.plots)
            @test plt_n isa Scatter
            @test length(plt_n[1][]) == 1 && plt_n[1][][1][2] == 1.0
            fig_r = Diagnostics.plot_singular_spectrum([[1e300, 1e-300]]; normalized = false)
            plt_r = only(only(plot_axes(fig_r)).scene.plots)
            @test plt_r isa Lines && length(plt_r[1][]) == 2
        end

        @testset "five new recipes guard mismatched lengths and invalid inputs" begin
            @test_throws r"^ArgumentError: plot_pareto_frontier:" Diagnostics.plot_pareto_frontier(
                [[16, 32]], [[1e-2, 1e-3]]; labels = ["a", "b"])
            @test_throws r"^ArgumentError: plot_pareto_frontier:" Diagnostics.plot_pareto_frontier(
                [[16]], [[1e-2, 1e-3]])
            @test_throws r"^ArgumentError: plot_pareto_frontier:" Diagnostics.plot_pareto_frontier(
                [[16, 32]], [[1e-2, 1e-3]]; cond_M = [[1.0, 2.0], [3.0, 4.0]])
            @test_throws r"^ArgumentError: plot_pareto_frontier:" Diagnostics.plot_pareto_frontier(
                [[16, 32]], [[1e-2, 1e-3]]; rel_dE = [[1.0]])

            @test_throws r"^ArgumentError: plot_conditioning_history:" Diagnostics.plot_conditioning_history(
                [0.0, 1.0], [[1.0, 2.0]]; labels = ["a", "b"])
            @test_throws r"^ArgumentError: plot_conditioning_history:" Diagnostics.plot_conditioning_history(
                [0.0, 1.0], [[1.0]])
            @test_throws r"^ArgumentError: plot_conditioning_history:" Diagnostics.plot_conditioning_history(
                [0.0, 1.0], [[1.0, 2.0]]; smin_M = [[0.1]])
            @test_throws r"^ArgumentError: plot_conditioning_history:" Diagnostics.plot_conditioning_history(
                [0.0, 1.0], [[1.0, 2.0]]; R_perp = [[0.1, 0.2], [0.3, 0.4]])

            @test_throws r"^ArgumentError: plot_singular_spectrum:" Diagnostics.plot_singular_spectrum(
                [[1.0, 0.5]]; labels = ["a", "b"])

            @test_throws r"^ArgumentError: plot_vlasov_diagnostics:" Diagnostics.plot_vlasov_diagnostics(
                [0.0, 1.0], [[1e-6, 2e-6]]; labels = ["a", "b"])
            @test_throws r"^ArgumentError: plot_vlasov_diagnostics:" Diagnostics.plot_vlasov_diagnostics(
                [0.0, 1.0], [[1e-6]])
            @test_throws r"^ArgumentError: plot_vlasov_diagnostics:" Diagnostics.plot_vlasov_diagnostics(
                [0.0, 1.0], [[1e-6, 2e-6]]; gauss_err = [[1e-8]])
            @test_throws r"^ArgumentError: plot_vlasov_diagnostics:" Diagnostics.plot_vlasov_diagnostics(
                [0.0, 1.0], [[1e-6, 2e-6]]; extra_invariant = [[1e-8, 2e-8], [3e-8, 4e-8]])

            @test_throws r"^ArgumentError: plot_symplecticity_audit:" Diagnostics.plot_symplecticity_audit(
                String[], Float64[])
            @test_throws r"^ArgumentError: plot_symplecticity_audit:" Diagnostics.plot_symplecticity_audit(
                ["a", "b"], [1e-12])
            @test_throws r"^ArgumentError: plot_symplecticity_audit:" Diagnostics.plot_symplecticity_audit(
                ["a", "b"], [1e-12, 1e-10]; det_err = [1e-14])

            # Empty primary series (including nested xs with empty ys)
            @test_throws r"^ArgumentError: plot_pareto_frontier:.*non-empty" Diagnostics.plot_pareto_frontier(
                [[16, 32], [12, 24]], Vector{Float64}[])
            @test_throws r"^ArgumentError: plot_conditioning_history:.*non-empty" Diagnostics.plot_conditioning_history(
                [[0.0, 1.0], [0.0, 1.0]], Vector{Float64}[])
            @test_throws r"^ArgumentError: plot_vlasov_diagnostics:.*non-empty" Diagnostics.plot_vlasov_diagnostics(
                [[0.0, 1.0], [0.0, 1.0]], Vector{Float64}[])
            @test_throws r"^ArgumentError: plot_singular_spectrum:.*non-empty" Diagnostics.plot_singular_spectrum(
                Vector{Float64}[])

            # Bool / non-real numeric inputs and non-string title/labels
            @test_throws r"^ArgumentError: plot_pareto_frontier:.*Bool" Diagnostics.plot_pareto_frontier(
                [[true, false]], [[1e-2, 1e-3]])
            @test_throws r"^ArgumentError: plot_pareto_frontier:.*Bool" Diagnostics.plot_pareto_frontier(
                [[16, 32]], [[true, false]])
            @test_throws r"^ArgumentError: plot_conditioning_history:.*Bool" Diagnostics.plot_conditioning_history(
                [0.0, 1.0], [[true, false]])
            @test_throws r"^ArgumentError: plot_conditioning_history:.*Bool" Diagnostics.plot_conditioning_history(
                [true, false], [[10.0, 12.0]])
            @test_throws r"^ArgumentError: plot_singular_spectrum:.*Bool" Diagnostics.plot_singular_spectrum(
                [[true, false]])
            @test_throws r"^ArgumentError: plot_singular_spectrum:.*normalized" Diagnostics.plot_singular_spectrum(
                [[10.0, 2.0]]; normalized = "yes")
            @test_throws r"^ArgumentError: plot_vlasov_diagnostics:.*Bool" Diagnostics.plot_vlasov_diagnostics(
                [0.0, 1.0], [[true, false]])
            @test_throws r"^ArgumentError: plot_vlasov_diagnostics:.*extra_label" Diagnostics.plot_vlasov_diagnostics(
                [0.0, 1.0], [[1e-6, 2e-6]]; extra_label = 42)
            @test_throws r"^ArgumentError: plot_symplecticity_audit:.*Bool" Diagnostics.plot_symplecticity_audit(
                ["a", "b"], [true, false])
            @test_throws r"^ArgumentError: plot_symplecticity_audit:.*Bool" Diagnostics.plot_symplecticity_audit(
                ["a", "b"], [1e-12, 1e-10]; det_err = [true, false])
            @test_throws r"^ArgumentError: plot_singular_spectrum:.*title" Diagnostics.figures(
                Dict{String, Any}("kind" => "spectrum", "spectra" => [[10.0, 2.0]],
                "title" => 42))
            @test_throws r"^ArgumentError: plot_pareto_frontier:.*title" Diagnostics.plot_pareto_frontier(
                [[16, 32]], [[1e-2, 1e-3]]; title = 42)
            @test_throws r"^ArgumentError: plot_pareto_frontier:.*real numeric" Diagnostics.plot_pareto_frontier(
                [[16, 32]], [[1.0 + 0im, 2.0 + 0im]])
            @test_throws r"^ArgumentError: plot_singular_spectrum:.*real numeric" Diagnostics.plot_singular_spectrum(
                [["a", "b"]])
            @test_throws r"^ArgumentError: plot_symplecticity_audit:.*real numeric" Diagnostics.plot_symplecticity_audit(
                ["a", "b"], [1.0 + 0im, 2.0 + 0im])
        end

        @testset "AbstractVector views, ranges, and non-vector iterables in plot recipes" begin
            # Ranges, SubArrays, and generators/tuples all work without errors and preserve values.
            t_range = 0.0:0.25:1.0
            mat_y = [1e-2 5e-3 2e-3 1e-3 5e-4; 2e-2 1e-2 4e-3 2e-3 1e-3]
            y_views = [view(mat_y, 1, :), view(mat_y, 2, :)]
            fig_v = Diagnostics.plot_vlasov_diagnostics(t_range, y_views;
                labels = ["v1", "v2"], gauss_err = y_views, extra_invariant = y_views)
            @test fig_v isa Figure
            @test length(filter(x -> x isa Axis, fig_v.content)) == 3

            fig_gen = Diagnostics.plot_pareto_frontier(
                (16, 32, 64),
                ((2e-2, 5e-3, 8e-4), (1e-2, 2e-3, 3e-4));
                labels = ["g1", "g2"])
            @test fig_gen isa Figure
            @test length(filter(x -> x isa Axis, fig_gen.content)) == 1

            # `animate_solution` updates the plotted profile in place across all frames.
            anim_path = joinpath(directory, "inplace-anim.mp4")
            fig_a = Diagnostics.animate_solution(problem, result; path = anim_path)
            @test fig_a isa Figure
            @test isfile(anim_path) && filesize(anim_path) > 0
            ax_a = only(filter(x -> x isa Axis, fig_a.content))
            line_pts = only(ax_a.scene.plots)[1][]
            u_last = result.solution.u[ntime(result.solution)]
            @test length(line_pts) == length(u_last)
            @test isapprox([pt[2] for pt in line_pts], u_last; rtol = 16 * eps(Float64))
        end

        @testset "offset-axis vectors (OffsetVector and zero-based AbstractVector) in plot recipes" begin
            prob_bx = Wave.problem(; T = Float64, D = 1, timespan = (0.0, 0.15),
                timestep = 0.05, xspan = (0.0, 1.0), xstep = 0.25)
            sol_bx = integrate(prob_bx, BoxScheme())
            t_off = sol_bx.solution.t   # 0-based OffsetVector returned by `integrate`
            t_1b = collect(t_off)
            e_1b = [1e-3, 2e-3, 3e-3, 4e-3]
            e_off = ZeroBasedPlotVec(e_1b)

            @test Diagnostics.plot_energy_error(t_off, [e_1b]) isa Figure
            @test Diagnostics.plot_energy_error(t_1b, [e_off]) isa Figure
            @test Diagnostics.plot_conditioning_history(t_off, [e_1b]) isa Figure
            @test Diagnostics.plot_conditioning_history(t_1b, [e_off]) isa Figure
            @test Diagnostics.plot_pareto_frontier([t_off], [e_1b]) isa Figure
            @test Diagnostics.plot_pareto_frontier([t_1b], [e_off]) isa Figure
            @test Diagnostics.plot_pareto_frontier(
                ZeroBasedPlotVec([16.0, 32.0, 64.0]), [[1e-2, 5e-3, 1e-3]];
                labels = ["a"]) isa Figure
            @test Diagnostics.plot_vlasov_diagnostics(
                t_off, [e_1b]; gauss_err = [e_1b]) isa Figure
            @test Diagnostics.plot_vlasov_diagnostics(
                t_1b, [e_off]; gauss_err = [e_off]) isa Figure

            fig_spec_off = Diagnostics.plot_singular_spectrum([e_off])
            @test fig_spec_off isa Figure
            ax_spec_off = only(filter(x -> x isa Axis, fig_spec_off.content))
            pts_spec_off = only(ax_spec_off.scene.plots)[1][]
            @test [p[1] for p in pts_spec_off] == [1.0, 2.0, 3.0, 4.0]

            fig_symp_off = Diagnostics.plot_symplecticity_audit(
                ["a", "b", "c", "d"], e_off; det_err = e_off)
            @test fig_symp_off isa Figure
            for ax_s in filter(x -> x isa Axis, fig_symp_off.content)
                pts_s = only(ax_s.scene.plots)[1][]
                @test [p[1] for p in pts_s] == [1.0, 2.0, 3.0, 4.0]
            end
        end

        @testset "P1 MultisymplecticPDEProblem solutions and animations" begin
            for T in (Float64, Float32)
                # D = 1: Wave with BoxScheme()
                p_w = Wave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(0.2)), timestep = T(0.05), xstep = one(T) / 16)
                r_w = integrate(p_w, BoxScheme())
                nx_w = length(MultisymplecticIntegrators.xgrid(p_w))
                nt_w = ntime(r_w.solution) + 1
                @test nt_w != nx_w

                pdf_w = joinpath(directory, "ms-wave-$(T).pdf")
                fig_w = Diagnostics.plot_solution(p_w, r_w; path = pdf_w,
                    title = "Wave MS $(T)")
                @test fig_w isa Figure
                @test isfile(pdf_w) && filesize(pdf_w) > 0
                axes_w = filter(x -> x isa Axis, fig_w.content)
                @test length(axes_w) == 1
                @test axes_w[1].xlabelsize[] == 22
                @test axes_w[1].ylabelsize[] == 22
                @test axes_w[1].xticklabelsize[] == 16
                @test axes_w[1].titlesize[] == 20
                hms_w = [plt for ax in axes_w for plt in ax.scene.plots if plt isa Heatmap]
                @test length(hms_w) == 1
                @test size(hms_w[1][3][]) == (nx_w, nt_w)
                _, _, u_w = solution_data(p_w, r_w)
                @test isapprox(hms_w[1][3][], Float32.(permutedims(u_w[1]));
                    rtol = 8 * eps(Float32))
                lbls_w = filter(x -> x isa Label, fig_w.content)
                @test length(lbls_w) == 1
                @test only(lbls_w).font[] == Diagnostics.plot_theme().Label.font[]

                mp4_w = joinpath(directory, "ms-wave-$(T).mp4")
                anim_w = Diagnostics.animate_solution(p_w, r_w; path = mp4_w,
                    title = "Wave MS")
                @test anim_w isa Figure
                @test isfile(mp4_w) && filesize(mp4_w) > 0
                ax_aw = only(filter(x -> x isa Axis, anim_w.content))
                @test ax_aw.xlabelsize[] == 22
                @test ax_aw.title[] == "Wave MS, t = $(r_w.solution.t[ntime(r_w.solution)])"
                pts_aw = only(ax_aw.scene.plots)[1][]
                @test length(pts_aw) == nx_w
                @test isapprox([pt[2] for pt in pts_aw],
                    r_w.solution.z[ntime(r_w.solution)][1:nx_w]; rtol = 16 * eps(T))

                # D = 2: PeriodicVectorWave with GaussLegendreMRK(2, 2)
                p_pvw = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(0.2)), timestep = T(0.05),
                    xstep = 2 * T(π) / 16)
                r_pvw = integrate(p_pvw, GaussLegendreMRK(2, 2))
                nx_pvw = length(MultisymplecticIntegrators.xgrid(p_pvw))
                nt_pvw = ntime(r_pvw.solution) + 1
                @test nt_pvw != nx_pvw

                pdf_pvw = joinpath(directory, "ms-pvw-$(T).pdf")
                fig_pvw = Diagnostics.plot_solution(p_pvw, r_pvw; path = pdf_pvw)
                @test fig_pvw isa Figure
                @test isfile(pdf_pvw) && filesize(pdf_pvw) > 0
                axes_pvw = filter(x -> x isa Axis, fig_pvw.content)
                @test length(axes_pvw) == 2
                @test all(ax -> ax.xlabelsize[] == 22, axes_pvw)
                hms_pvw = [plt for ax in axes_pvw
                           for plt in ax.scene.plots if plt isa Heatmap]
                @test length(hms_pvw) == 2
                @test all(hm -> size(hm[3][]) == (nx_pvw, nt_pvw), hms_pvw)
                _, _, u_pvw = solution_data(p_pvw, r_pvw)
                for d in 1:2
                    @test isapprox(hms_pvw[d][3][], Float32.(permutedims(u_pvw[d]));
                        rtol = 8 * eps(Float32))
                end

                mp4_pvw = joinpath(directory, "ms-pvw-$(T).mp4")
                anim_pvw = Diagnostics.animate_solution(p_pvw, r_pvw; path = mp4_pvw)
                @test anim_pvw isa Figure
                @test isfile(mp4_pvw) && filesize(mp4_pvw) > 0
                ax_apvw = only(filter(x -> x isa Axis, anim_pvw.content))
                @test ax_apvw.title[] == "t = $(r_pvw.solution.t[ntime(r_pvw.solution)])"
                pts_apvw = only(ax_apvw.scene.plots)[1][]
                @test length(pts_apvw) == nx_pvw
                @test isapprox([pt[2] for pt in pts_apvw],
                    r_pvw.solution.z[ntime(r_pvw.solution)][1:nx_pvw]; rtol = 16 * eps(T))
            end
        end
    finally
        rm(directory; recursive = true, force = true)
    end
end
