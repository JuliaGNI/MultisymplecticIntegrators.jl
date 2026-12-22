module MultisymplecticIntegratorsPlots

using Makie

# `using Makie` exports a wide set of names of this ecosystem — its `TimeSeries` recipe is the one
# that clashes with `GeometricSolutions`' — so the names of this package are reached through the
# module (`M.solution_data`, `M.LagrangianPDEProblem`), and the names used bare here are Makie's.
import MultisymplecticIntegrators
import MultisymplecticIntegrators: Diagnostics
import Makie: wong_colors

const M = MultisymplecticIntegrators

# ---- the one theme -----------------------------------------------------------
#
# Every font size, font weight, line width, marker size and colour of every figure here comes from
# this theme: no method below sets one of its own. That is what makes a figure of this package sit
# beside one of the ecosystem's other packages without a visible change of typeface size, and it is
# why the methods apply the theme themselves: the attributes named here are this theme's in every
# figure, whatever ambient theme the caller set.
#
# The colour cycle is Wong's palette as `wong_colors()` provides it, which is colour-blind safe;
# its order is fixed, so a role keeps its colour across a set of figures.
const PLOT_THEME = Theme(
    fontsize = 18,
    palette = (color = wong_colors(),),
    Label = (font = :bold,),
    Lines = (linewidth = 2,),
    Scatter = (markersize = 10,),
    Axis = (
        xlabelsize = 22,
        ylabelsize = 22,
        xticklabelsize = 16,
        yticklabelsize = 16,
        titlesize = 20
    )
)

Diagnostics.plot_theme() = PLOT_THEME

# Four times as wide as tall per panel, so that figures of different panel counts can be included at
# one width; a caller passes `figsize` for anything else.
const FIGURE_WIDTH = 1200
const PANEL_HEIGHT = 300

# ---- the data of a figure ----------------------------------------------------
#
# A figure is drawn from plain vectors: the step times, the space grid, and one `nt × nx` matrix of
# the field per component. The run of `integrate` and the archive `scripts/archives.jl` writes both
# reduce to that, which is what keeps the drawing below free of problems and solution objects.

function solution_fields(problem::M.LagrangianPDEProblem, result)
    t, x, u = M.solution_data(problem, result)
    return (t = t, x = x, u = u, heading = "")
end

function solution_fields(problem::M.MultisymplecticPDEProblem, result)
    t, x, u = M.solution_data(problem, result)
    return (t = t, x = x, u = u, heading = "")
end

function solution_fields(data::AbstractDict)
    t = collect(data["t"])
    x = collect(data["x"])
    T = promote_type(eltype(t), eltype(x))
    u = [convert(Matrix{T}, component) for component in data["u"]]
    return (t = convert(Vector{T}, t), x = convert(Vector{T}, x), u = u,
        heading = _solution_heading(data))
end

# A heading naming the run, for a figure taken out of the directory it was drawn in.
function _solution_heading(data)
    name = get(data, "stem", "")
    label = get(data, "label", "")
    problem = get(data, "problem_label", "")
    parts = filter(!isempty, (problem, label))
    headline = isempty(parts) ? "" : join(parts, " — ")
    step = haskey(data, "timestep") ? ", Δt = $(data["timestep"])" : ""
    return isempty(headline) ? name : headline * step
end

function _figsize(figsize, panels)
    figsize === nothing ? (FIGURE_WIDTH, PANEL_HEIGHT * panels) : figsize
end

# ---- the space-time plot -----------------------------------------------------

function Diagnostics.plot_solution(problem::M.LagrangianPDEProblem, result; path = nothing,
        title = nothing, figsize = nothing)
    return draw_solution(solution_fields(problem, result); path = path, title = title,
        figsize = figsize)
end

function Diagnostics.plot_solution(problem::M.MultisymplecticPDEProblem, result;
        path = nothing, title = nothing, figsize = nothing)
    return draw_solution(solution_fields(problem, result); path = path, title = title,
        figsize = figsize)
end

function Diagnostics.plot_solution(data::AbstractDict; path = nothing, title = nothing,
        figsize = nothing)
    return draw_solution(solution_fields(data); path = path, title = title, figsize = figsize)
end

function draw_solution(fields; path = nothing, title = nothing, figsize = nothing)
    heading = title === nothing ? fields.heading : title
    figure = with_theme(PLOT_THEME) do
        D = length(fields.u)
        fig = Figure(size = _figsize(figsize, D))
        isempty(heading) ||
            Label(fig[0, 1], heading; tellwidth = false)
        for d in 1:D
            ax = Axis(fig[d, 1]; xlabel = "x", ylabel = "t",
                title = D == 1 ? "" : "component $d")
            # An interval range and not the grid: a heatmap of a matrix takes the extent of the
            # cells, which is what a vector format such as PDF can place. Makie lays the first
            # dimension of the matrix along the first interval, so the `nt × nx` field is
            # transposed to put space across and time up.
            shading = heatmap!(
                ax, fields.x[1] .. fields.x[end], fields.t[1] .. fields.t[end],
                permutedims(fields.u[d]))
            Colorbar(fig[d, 2], shading; label = "u")
        end
        fig
    end
    path === nothing || save(path, figure)
    return figure
end

# ---- the energy error over time ---------------------------------------------

function Diagnostics.plot_energy_error(times, errors; labels = nothing, path = nothing,
        title = nothing, figsize = nothing)
    length(errors) == length(labels === nothing ? errors : labels) ||
        throw(ArgumentError("$(length(errors)) error series against $(length(labels)) labels"))
    heading = title === nothing ? "" : title
    figure = with_theme(PLOT_THEME) do
        fig = Figure(size = _figsize(figsize, 1))
        isempty(heading) || Label(fig[0, 1], heading; tellwidth = false)
        ax = Axis(fig[1, 1]; xlabel = "t", ylabel = "|ΔH / H₀|", yscale = log10)
        drawn = 0
        for (i, series) in enumerate(errors)
            t = _as_vector(eltype(times) <: AbstractVector ? times[i] : times)
            e = _as_vector(series)
            length(t) == length(e) || throw(ArgumentError(
                "series $(i) has $(length(e)) errors against $(length(t)) times"))
            # A logarithmic axis cannot carry a zero, and the first point of every series is one by
            # construction. The point is dropped from the time vector as well, so that the curve
            # stays whole instead of breaking at round-off.
            keep = [k for k in eachindex(e) if isfinite(e[k]) && e[k] > 0]
            isempty(keep) && continue
            lines!(ax, t[keep], e[keep];
                label = labels === nothing ? "run $i" : labels[i])
            drawn += 1
        end
        # A legend names the series the axis carries, so it is drawn only when there is one: over an
        # empty axis Makie refuses it, and a figure of nothing is a failed draw rather than a
        # comparison.
        iszero(drawn) || Legend(fig[1, 2], ax; framevisible = false)
        fig
    end
    path === nothing || save(path, figure)
    return figure
end

function Diagnostics.plot_energy_error(data::AbstractDict; path = nothing, title = nothing,
        figsize = nothing)
    times = data["t"]
    errors = data["errors"]
    labels = get(data, "labels", nothing)
    heading = title === nothing ? get(data, "title", "") : title
    return Diagnostics.plot_energy_error(times, errors; labels = labels, path = path,
        title = heading, figsize = figsize)
end

# ---- the animation -----------------------------------------------------------

function Diagnostics.animate_solution(problem::M.LagrangianPDEProblem, result; path,
        framerate = 15, title = nothing, figsize = nothing)
    fields = solution_fields(problem, result)
    heading = title === nothing ? "" : title
    figure = with_theme(PLOT_THEME) do
        u = fields.u[1]
        fig = Figure(size = _figsize(figsize, 1))
        ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "u", title = heading)
        profile = Observable(collect(view(u, 1, :)))
        lines!(ax, fields.x, profile)
        record(fig, path, axes(u, 1); framerate = framerate) do n
            copyto!(profile[], view(u, n, :))
            notify(profile)
            ax.title = isempty(heading) ? "t = $(fields.t[n])" :
                       "$(heading), t = $(fields.t[n])"
            return nothing
        end
        fig
    end
    return figure
end

function Diagnostics.animate_solution(problem::M.MultisymplecticPDEProblem, result; path,
        framerate = 15, title = nothing, figsize = nothing)
    fields = solution_fields(problem, result)
    heading = title === nothing ? "" : title
    figure = with_theme(PLOT_THEME) do
        u = fields.u[1]
        fig = Figure(size = _figsize(figsize, 1))
        ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "u", title = heading)
        profile = Observable(collect(view(u, 1, :)))
        lines!(ax, fields.x, profile)
        record(fig, path, axes(u, 1); framerate = framerate) do n
            copyto!(profile[], view(u, n, :))
            notify(profile)
            ax.title = isempty(heading) ? "t = $(fields.t[n])" :
                       "$(heading), t = $(fields.t[n])"
            return nothing
        end
        fig
    end
    return figure
end

# ---- shared helpers for multi-panel log-axis recipes -------------------------

function _validate_title(fn::AbstractString, title)
    title === nothing && return ""
    title isa AbstractString || throw(ArgumentError(
        "$fn: title must be a string or nothing, got $(typeof(title))"))
    return String(title)
end

_as_vector(vals::AbstractVector) = Base.has_offset_axes(vals) ? collect(vals) : vals
_as_vector(vals) = collect(vals)

function _validate_real_series(fn::AbstractString, name::AbstractString, vals)
    v = _as_vector(vals)
    for x in v
        x isa Bool && throw(ArgumentError("$fn: $name must not contain Bool entries"))
        x isa Real || throw(ArgumentError(
            "$fn: $name must contain real numeric entries, got $(typeof(x))"))
    end
    return v
end

function _is_nested_series(xs)
    return eltype(xs) <: AbstractVector || (!isempty(xs) && first(xs) isa AbstractVector)
end

function _series_x(xs, i::Int, nseries::Int, fn::AbstractString, xname::AbstractString)
    if _is_nested_series(xs)
        length(xs) == nseries || throw(ArgumentError(
            "$fn: $nseries series against $(length(xs)) $xname vectors"))
        return _as_vector(xs[i])
    end
    return _as_vector(xs)
end

function _validate_series_panel(
        fn::AbstractString, xs, ys, xname::AbstractString, yname::AbstractString,
        nseries::Int)
    isempty(ys) && throw(ArgumentError("$fn: $yname must be non-empty"))
    length(ys) == nseries || throw(ArgumentError(
        "$fn: $nseries primary series against $(length(ys)) $yname series"))
    nested = _is_nested_series(xs)
    if nested
        length(xs) == nseries || throw(ArgumentError(
            "$fn: $nseries series against $(length(xs)) $xname vectors"))
        x_shared = nothing
    else
        x_shared = _validate_real_series(fn, xname, xs)
    end
    for (i, series) in enumerate(ys)
        x = nested ? _validate_real_series(fn, xname, xs[i]) : x_shared
        y = _validate_real_series(fn, yname, series)
        length(x) == length(y) || throw(ArgumentError(
            "$fn: series $i has $(length(y)) $yname values against $(length(x)) $xname values"))
    end
    return nothing
end

function _draw_log_panel!(fig, row::Int, xs, ys, labels, fn::AbstractString,
        xname::AbstractString; xlabel::AbstractString, ylabel::AbstractString,
        xscale = identity)
    ax = Axis(fig[row, 1]; xlabel = xlabel, ylabel = ylabel, xscale = xscale,
        yscale = log10)
    drawn = 0
    nseries = length(ys)
    nested = _is_nested_series(xs)
    x_shared = nested ? nothing : _as_vector(xs)
    for (i, series) in enumerate(ys)
        x = nested ? _series_x(xs, i, nseries, fn, xname) : x_shared
        y = _as_vector(series)
        keep = if xscale === log10
            [k
             for k in eachindex(y)
             if isfinite(x[k]) && x[k] > 0 && isfinite(y[k]) && y[k] > 0]
        else
            [k for k in eachindex(y) if isfinite(x[k]) && isfinite(y[k]) && y[k] > 0]
        end
        isempty(keep) && continue
        lbl = labels === nothing ? "run $i" : string(labels[i])
        # `Cycled(i)` takes the theme palette's i-th colour, so a run keeps its colour in every
        # panel and as a line or a single point, whatever an earlier series left undrawn.
        if length(keep) == 1
            scatter!(ax, x[keep], y[keep]; label = lbl, color = Cycled(i))
        else
            lines!(ax, x[keep], y[keep]; label = lbl, color = Cycled(i))
        end
        drawn += 1
    end
    iszero(drawn) || Legend(fig[row, 2], ax; framevisible = false)
    return drawn
end

# ---- Pareto frontier ---------------------------------------------------------

function Diagnostics.plot_pareto_frontier(dofs, errors; labels = nothing, cond_M = nothing,
        rel_dE = nothing, path = nothing, title = nothing, figsize = nothing)
    nseries = length(errors)
    labels === nothing || length(labels) == nseries ||
        throw(ArgumentError(
            "plot_pareto_frontier: $nseries error series against $(length(labels)) labels"))
    _validate_series_panel("plot_pareto_frontier", dofs, errors, "dof", "error", nseries)
    cond_M === nothing || _validate_series_panel(
        "plot_pareto_frontier", dofs, cond_M, "dof", "cond_M", nseries)
    rel_dE === nothing || _validate_series_panel(
        "plot_pareto_frontier", dofs, rel_dE, "dof", "rel_dE", nseries)
    panels = 1 + (cond_M !== nothing ? 1 : 0) + (rel_dE !== nothing ? 1 : 0)
    heading = _validate_title("plot_pareto_frontier", title)
    figure = with_theme(PLOT_THEME) do
        fig = Figure(size = _figsize(figsize, panels))
        isempty(heading) || Label(fig[0, 1], heading; tellwidth = false)
        row = 1
        _draw_log_panel!(fig, row, dofs, errors, labels, "plot_pareto_frontier", "dof";
            xlabel = "DOF", ylabel = "error", xscale = log10)
        if cond_M !== nothing
            row += 1
            _draw_log_panel!(fig, row, dofs, cond_M, labels, "plot_pareto_frontier", "dof";
                xlabel = "DOF", ylabel = "κ(M)", xscale = log10)
        end
        if rel_dE !== nothing
            row += 1
            _draw_log_panel!(fig, row, dofs, rel_dE, labels, "plot_pareto_frontier", "dof";
                xlabel = "DOF", ylabel = "|ΔH / H₀|", xscale = log10)
        end
        fig
    end
    path === nothing || save(path, figure)
    return figure
end

function Diagnostics.plot_pareto_frontier(data::AbstractDict; path = nothing,
        title = nothing, figsize = nothing)
    dofs = data["dofs"]
    errors = data["errors"]
    labels = get(data, "labels", nothing)
    cond_M = get(data, "cond_M", nothing)
    rel_dE = get(data, "rel_dE", nothing)
    heading = title === nothing ? get(data, "title", nothing) : title
    return Diagnostics.plot_pareto_frontier(dofs, errors; labels = labels, cond_M = cond_M,
        rel_dE = rel_dE, path = path, title = heading, figsize = figsize)
end

# ---- conditioning history ----------------------------------------------------

function Diagnostics.plot_conditioning_history(times, cond_M; labels = nothing,
        smin_M = nothing, R_perp = nothing, path = nothing, title = nothing,
        figsize = nothing)
    nseries = length(cond_M)
    labels === nothing || length(labels) == nseries ||
        throw(ArgumentError(
            "plot_conditioning_history: $nseries series against $(length(labels)) labels"))
    _validate_series_panel(
        "plot_conditioning_history", times, cond_M, "time", "cond_M", nseries)
    smin_M === nothing || _validate_series_panel(
        "plot_conditioning_history", times, smin_M, "time", "smin_M", nseries)
    R_perp === nothing || _validate_series_panel(
        "plot_conditioning_history", times, R_perp, "time", "R_perp", nseries)
    panels = 1 + (smin_M !== nothing ? 1 : 0) + (R_perp !== nothing ? 1 : 0)
    heading = _validate_title("plot_conditioning_history", title)
    figure = with_theme(PLOT_THEME) do
        fig = Figure(size = _figsize(figsize, panels))
        isempty(heading) || Label(fig[0, 1], heading; tellwidth = false)
        row = 1
        _draw_log_panel!(fig, row, times, cond_M, labels, "plot_conditioning_history",
            "time"; xlabel = "t", ylabel = "κ(M)")
        if smin_M !== nothing
            row += 1
            _draw_log_panel!(fig, row, times, smin_M, labels, "plot_conditioning_history",
                "time"; xlabel = "t", ylabel = "σ_min(M)")
        end
        if R_perp !== nothing
            row += 1
            _draw_log_panel!(fig, row, times, R_perp, labels, "plot_conditioning_history",
                "time"; xlabel = "t", ylabel = "R_⊥")
        end
        fig
    end
    path === nothing || save(path, figure)
    return figure
end

function Diagnostics.plot_conditioning_history(data::AbstractDict; path = nothing,
        title = nothing, figsize = nothing)
    times = data["t"]
    cond_M = data["cond_M"]
    labels = get(data, "labels", nothing)
    smin_M = get(data, "smin_M", nothing)
    R_perp = get(data, "R_perp", nothing)
    heading = title === nothing ? get(data, "title", nothing) : title
    return Diagnostics.plot_conditioning_history(times, cond_M; labels = labels,
        smin_M = smin_M, R_perp = R_perp, path = path, title = heading, figsize = figsize)
end

# ---- singular spectrum -------------------------------------------------------

function Diagnostics.plot_singular_spectrum(spectra; labels = nothing, normalized = true,
        path = nothing, title = nothing, figsize = nothing)
    nseries = length(spectra)
    nseries ≥ 1 || throw(ArgumentError(
        "plot_singular_spectrum: spectra must be non-empty"))
    labels === nothing || length(labels) == nseries ||
        throw(ArgumentError(
            "plot_singular_spectrum: $nseries spectra against $(length(labels)) labels"))
    normalized isa Bool || throw(ArgumentError(
        "plot_singular_spectrum: normalized must be a Bool, got $(typeof(normalized))"))
    heading = _validate_title("plot_singular_spectrum", title)
    validated = [_validate_real_series("plot_singular_spectrum", "spectra", raw)
                 for raw in spectra]
    ylabel = normalized ? "σᵢ / σ₁" : "σᵢ"
    figure = with_theme(PLOT_THEME) do
        fig = Figure(size = _figsize(figsize, 1))
        isempty(heading) || Label(fig[0, 1], heading; tellwidth = false)
        ax = Axis(fig[1, 1]; xlabel = "mode index", ylabel = ylabel, yscale = log10)
        drawn = 0
        for (i, vals) in enumerate(validated)
            keep = [k for k in eachindex(vals) if isfinite(vals[k]) && vals[k] > 0]
            isempty(keep) && continue
            y = float.(vals[keep])
            if normalized
                y = y ./ maximum(y)
                # The division can underflow a positive value to zero, which a log axis drops.
                kept = [j for j in eachindex(y) if y[j] > 0]
                keep = keep[kept]
                y = y[kept]
            end
            lbl = labels === nothing ? "series $i" : string(labels[i])
            if length(keep) == 1
                scatter!(ax, keep, y; label = lbl, color = Cycled(i))
            else
                lines!(ax, keep, y; label = lbl, color = Cycled(i))
            end
            drawn += 1
        end
        iszero(drawn) || Legend(fig[1, 2], ax; framevisible = false)
        fig
    end
    path === nothing || save(path, figure)
    return figure
end

function Diagnostics.plot_singular_spectrum(data::AbstractDict; path = nothing,
        title = nothing, figsize = nothing)
    spectra = data["spectra"]
    labels = get(data, "labels", nothing)
    normalized = get(data, "normalized", true)
    heading = title === nothing ? get(data, "title", nothing) : title
    return Diagnostics.plot_singular_spectrum(spectra; labels = labels,
        normalized = normalized, path = path, title = heading, figsize = figsize)
end

# ---- Vlasov diagnostics ------------------------------------------------------

function Diagnostics.plot_vlasov_diagnostics(times, energy_err; labels = nothing,
        gauss_err = nothing, extra_invariant = nothing, extra_label = "invariant drift",
        path = nothing, title = nothing, figsize = nothing)
    nseries = length(energy_err)
    labels === nothing || length(labels) == nseries ||
        throw(ArgumentError(
            "plot_vlasov_diagnostics: $nseries series against $(length(labels)) labels"))
    _validate_series_panel(
        "plot_vlasov_diagnostics", times, energy_err, "time", "energy_err", nseries)
    gauss_err === nothing || _validate_series_panel(
        "plot_vlasov_diagnostics", times, gauss_err, "time", "gauss_err", nseries)
    extra_invariant === nothing || _validate_series_panel(
        "plot_vlasov_diagnostics", times, extra_invariant, "time", "extra_invariant",
        nseries)
    extra_label isa AbstractString || throw(ArgumentError(
        "plot_vlasov_diagnostics: extra_label must be a string, got $(typeof(extra_label))"))
    panels = 1 + (gauss_err !== nothing ? 1 : 0) + (extra_invariant !== nothing ? 1 : 0)
    heading = _validate_title("plot_vlasov_diagnostics", title)
    figure = with_theme(PLOT_THEME) do
        fig = Figure(size = _figsize(figsize, panels))
        isempty(heading) || Label(fig[0, 1], heading; tellwidth = false)
        row = 1
        _draw_log_panel!(fig, row, times, energy_err, labels, "plot_vlasov_diagnostics",
            "time"; xlabel = "t", ylabel = "|ΔE / E₀|")
        if gauss_err !== nothing
            row += 1
            _draw_log_panel!(fig, row, times, gauss_err, labels, "plot_vlasov_diagnostics",
                "time"; xlabel = "t", ylabel = "‖r_Gauss‖")
        end
        if extra_invariant !== nothing
            row += 1
            _draw_log_panel!(fig, row, times, extra_invariant, labels,
                "plot_vlasov_diagnostics", "time"; xlabel = "t",
                ylabel = string(extra_label))
        end
        fig
    end
    path === nothing || save(path, figure)
    return figure
end

function Diagnostics.plot_vlasov_diagnostics(data::AbstractDict; path = nothing,
        title = nothing, figsize = nothing)
    times = data["t"]
    energy_err = data["energy_err"]
    labels = get(data, "labels", nothing)
    gauss_err = get(data, "gauss_err", nothing)
    extra_invariant = get(data, "extra_invariant", nothing)
    extra_label = get(data, "extra_label", "invariant drift")
    heading = title === nothing ? get(data, "title", nothing) : title
    return Diagnostics.plot_vlasov_diagnostics(times, energy_err; labels = labels,
        gauss_err = gauss_err, extra_invariant = extra_invariant,
        extra_label = extra_label, path = path, title = heading, figsize = figsize)
end

# ---- symplecticity audit -----------------------------------------------------

function Diagnostics.plot_symplecticity_audit(labels, defects; det_err = nothing,
        path = nothing, title = nothing, figsize = nothing)
    n = length(labels)
    n ≥ 1 || throw(ArgumentError("plot_symplecticity_audit: labels must be non-empty"))
    length(defects) == n || throw(ArgumentError(
        "plot_symplecticity_audit: $n labels against $(length(defects)) defects"))
    det_err === nothing || length(det_err) == n ||
        throw(ArgumentError(
            "plot_symplecticity_audit: $n labels against $(length(det_err)) det_err values"))
    panels = det_err === nothing ? 1 : 2
    heading = _validate_title("plot_symplecticity_audit", title)
    ticks = (collect(1:n), [string(l) for l in labels])
    dvals = _validate_real_series("plot_symplecticity_audit", "defects", defects)
    evals = det_err === nothing ? nothing :
            _validate_real_series("plot_symplecticity_audit", "det_err", det_err)
    figure = with_theme(PLOT_THEME) do
        fig = Figure(size = _figsize(figsize, panels))
        isempty(heading) || Label(fig[0, 1], heading; tellwidth = false)
        ax1 = Axis(fig[1, 1]; xlabel = "method", ylabel = "‖DΦᵀ J DΦ − J‖_∞",
            yscale = log10, xticks = ticks)
        keep1 = [k for k in eachindex(dvals) if isfinite(dvals[k]) && dvals[k] > 0]
        if !isempty(keep1)
            scatter!(ax1, keep1, dvals[keep1]; label = "‖DΦᵀ J DΦ − J‖_∞")
            Legend(fig[1, 2], ax1; framevisible = false)
        end
        if evals !== nothing
            ax2 = Axis(fig[2, 1]; xlabel = "method", ylabel = "|det(DΦ) − 1|",
                yscale = log10, xticks = ticks)
            keep2 = [k for k in eachindex(evals) if isfinite(evals[k]) && evals[k] > 0]
            if !isempty(keep2)
                scatter!(ax2, keep2, evals[keep2]; label = "|det(DΦ) − 1|")
                Legend(fig[2, 2], ax2; framevisible = false)
            end
        end
        fig
    end
    path === nothing || save(path, figure)
    return figure
end

function Diagnostics.plot_symplecticity_audit(data::AbstractDict; path = nothing,
        title = nothing, figsize = nothing)
    labels = data["labels"]
    defects = data["defects"]
    det_err = get(data, "det_err", nothing)
    heading = title === nothing ? get(data, "title", nothing) : title
    return Diagnostics.plot_symplecticity_audit(labels, defects; det_err = det_err,
        path = path, title = heading, figsize = figsize)
end

# ---- figures from an archive --------------------------------------------------
#
# The layer above the figures: given one archive, draw the figure its kind asks for. The archive
# is a plain dictionary of flat keys — see the schema in `scripts/README.md` — so this knows
# nothing about how a run was stored or which study made it, and nothing about where the figure is
# saved.

function Diagnostics.figures(data::AbstractDict)
    haskey(data, "kind") ||
        throw(ArgumentError("the archive has no \"kind\"; cannot tell what to draw"))
    kind = data["kind"]
    if kind == "solution"
        return Diagnostics.plot_solution(data)
    elseif kind == "energy"
        return Diagnostics.plot_energy_error(data)
    elseif kind == "pareto"
        return Diagnostics.plot_pareto_frontier(data)
    elseif kind == "conditioning"
        return Diagnostics.plot_conditioning_history(data)
    elseif kind == "spectrum"
        return Diagnostics.plot_singular_spectrum(data)
    elseif kind == "vlasov"
        return Diagnostics.plot_vlasov_diagnostics(data)
    elseif kind == "symplecticity"
        return Diagnostics.plot_symplecticity_audit(data)
    end
    throw(ArgumentError(
        "the archive has kind \"$(kind)\", and this module draws \"solution\", \"energy\", " *
        "\"pareto\", \"conditioning\", \"spectrum\", \"vlasov\", and \"symplecticity\""))
end

end
