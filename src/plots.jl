"""
    MultisymplecticIntegrators.Diagnostics

Figures for the integrators and structural audits of this package: a space-time plot of a
solution, the energy error of several runs over time, an animation of the field, 3-axis Pareto
frontiers, conditioning histories, singular-value spectra, Vlasov conservation panels,
symplecticity audits, and the dispatcher that turns one archived run into the figure its kind asks
for.

The methods are implemented in the `MultisymplecticIntegratorsPlots` extension, which loads
together with `Makie` or a backend such as `CairoMakie`. The declarations here hold the API and its
documentation, so that each name is documented whether or not a backend is loaded, and the
extension documents no name a second time.

# Why a submodule rather than top-level exports

`plot_solution` and `plot_energy_error` are names `GeometricProblems` already exports —
`plot_solution` from its problem submodules and `plot_energy_error` from its own `Diagnostics`.
Exporting plotting names from this package's top level would risk clashes in any scope that also
imports problem submodules. The extension therefore defines `Diagnostics.plot_*`, which extends
the declaration rather than shadowing a name, and a caller reaches it through
`MultisymplecticIntegrators.Diagnostics`.
"""
module Diagnostics

export plot_theme, plot_solution, plot_energy_error, animate_solution, figures,
       plot_pareto_frontier, plot_conditioning_history, plot_singular_spectrum,
       plot_vlasov_diagnostics, plot_symplecticity_audit

"""
    plot_theme()

The one theme of every figure of this package: the font sizes and weight, the line and marker
sizes, and the colour cycle.

A function rather than a value, because a Makie `Theme` can only exist where Makie does, and this
module is loaded whether or not a backend is. The extension defines it, and applies it inside each
figure method, so that no method sets a font, a line width or a colour of its own: the attributes
the theme names are the theme's in every figure, whatever ambient theme the caller set.
"""
function plot_theme end

"""
    plot_solution(problem, result; path = nothing, title = nothing, figsize = nothing)
    plot_solution(data::AbstractDict; kwargs...)

A space-time plot of one run: one heatmap panel per component of the field, the time axis running
up the page and the problem's output grid across it, with the values read off the panel's
colourbar.

`result` is what `integrate` returns, and `problem` the problem it was integrated with. The
dictionary form reads the archive that `scripts/archives.jl` writes, whose `"kind"` is `"solution"`.

# Keyword arguments

  - `path = nothing`: write the figure there, as a PDF by its extension, beside returning it.
  - `title = nothing`: the heading across the figure. `nothing` draws the heading of the archive,
    which names the run and its time step, and the form without an archive draws none; an empty
    string draws none either, whatever the archive holds.
  - `figsize = nothing`: the size of the figure, in pixels, as `(width, height)`.
"""
function plot_solution end

"""
    plot_energy_error(times, errors; labels = nothing, path = nothing, title = nothing, figsize = nothing)
    plot_energy_error(data::AbstractDict; kwargs...)

The relative energy error of several runs against time, on a logarithmic axis.

`errors` holds one series per run, in
[`energy_error`](@ref MultisymplecticIntegrators.energy_error)'s units, and `times` either one time
vector shared by every series or one per series. A zero error cannot be drawn on a logarithmic axis,
so its point is dropped from both vectors rather than masked, which keeps the curve whole. A series
with no drawable point is left out of the figure, and the legend names the series that were drawn:
a legend over an empty axis claims a result that the figure does not show.

The dictionary form reads an archive whose `"kind"` is `"energy"`.

# Keyword arguments

  - `labels = nothing`: one legend entry per series.
  - `path = nothing`: write the figure there, as a PDF by its extension.
  - `title = nothing`, `figsize = nothing`: as for [`plot_solution`](@ref); the form without an
    archive draws no heading.
"""
function plot_energy_error end

"""
    animate_solution(problem, result; path, framerate = 15, title = nothing, figsize = nothing)

An animation of the field `u(t, ·)` over the stored steps of one run, written to `path`.

Only the first component of the field is animated, whatever the problem's dimension `D`.

`result` is what `integrate` returns and `problem` the problem it was integrated with. The frame at
step `n` is the field on the problem's output grid, at the time of that step, so the animation shows
the solution of the discrete problem and nothing interpolated between the steps.

Each frame's axis title shows the time of its step. `title = nothing` draws no heading before that
time, as [`plot_solution`](@ref) draws none without an archive, and an empty string draws none
either; a title is drawn before the time.
"""
function animate_solution end

"""
    plot_pareto_frontier(dofs, errors; labels = nothing, cond_M = nothing, rel_dE = nothing, path = nothing, title = nothing, figsize = nothing)
    plot_pareto_frontier(data::AbstractDict; path = nothing, title = nothing, figsize = nothing)

Plot solution error against degree-of-freedom count on log-log axes, with optional secondary panels
for pullback conditioning `cond_M` and relative energy drift `rel_dE`.

`dofs` is either one shared DOF vector or one vector per series; `errors`, `cond_M`, and `rel_dE`
hold one vector per series. Non-positive or non-finite entries are dropped from logarithmic axes,
and legends are omitted for any panel with no drawable series.

The dictionary form reads an archive whose `"kind"` is `"pareto"`, requiring `"dofs"` and
`"errors"` and accepting optional `"labels"`, `"cond_M"`, `"rel_dE"`, and `"title"`.
"""
function plot_pareto_frontier end

"""
    plot_conditioning_history(times, cond_M; labels = nothing, smin_M = nothing, R_perp = nothing, path = nothing, title = nothing, figsize = nothing)
    plot_conditioning_history(data::AbstractDict; path = nothing, title = nothing, figsize = nothing)

Plot the time history of pullback conditioning `κ(M)` on a logarithmic vertical axis, with
optional secondary panels for smallest singular value `smin_M` and normal-manifold residual
`R_perp`.

`times` is either one shared time vector or one vector per series. Non-positive or non-finite
vertical values (and non-finite times) are dropped, and legends are omitted for empty panels.

The dictionary form reads an archive whose `"kind"` is `"conditioning"`, requiring `"t"` and
`"cond_M"` and accepting optional `"labels"`, `"smin_M"`, `"R_perp"`, and `"title"`.
"""
function plot_conditioning_history end

"""
    plot_singular_spectrum(spectra; labels = nothing, normalized = true, path = nothing, title = nothing, figsize = nothing)
    plot_singular_spectrum(data::AbstractDict; path = nothing, title = nothing, figsize = nothing)

Plot one or more singular-value spectra against mode index on a logarithmic vertical axis.

When `normalized = true`, each series is scaled by its largest positive finite singular value so
the spectrum starts at `1`. Non-positive and non-finite entries are dropped, and the legend is
omitted if no series has a drawable point.

The dictionary form reads an archive whose `"kind"` is `"spectrum"`, requiring `"spectra"` and
accepting optional `"labels"`, `"normalized"`, and `"title"`.
"""
function plot_singular_spectrum end

"""
    plot_vlasov_diagnostics(times, energy_err; labels = nothing, gauss_err = nothing, extra_invariant = nothing, extra_label = "invariant drift", path = nothing, title = nothing, figsize = nothing)
    plot_vlasov_diagnostics(data::AbstractDict; path = nothing, title = nothing, figsize = nothing)

Plot Vlasov conservation histories on logarithmic vertical axes: relative energy error
`energy_err`, with optional secondary panels for discrete Gauss-law residual `gauss_err` and an
additional invariant drift `extra_invariant` labelled by `extra_label`.

`times` is either one shared time vector or one vector per series. Non-positive and non-finite
vertical values are dropped, and legends are omitted on empty panels.

The dictionary form reads an archive whose `"kind"` is `"vlasov"`, requiring `"t"` and
`"energy_err"` and accepting optional `"labels"`, `"gauss_err"`, `"extra_invariant"`,
`"extra_label"`, and `"title"`.
"""
function plot_vlasov_diagnostics end

"""
    plot_symplecticity_audit(labels, defects; det_err = nothing, path = nothing, title = nothing, figsize = nothing)
    plot_symplecticity_audit(data::AbstractDict; path = nothing, title = nothing, figsize = nothing)

Plot symplecticity defects `‖DΦᵀ J DΦ − J‖_∞` per labelled method as scatter markers on a
logarithmic vertical axis, with an optional secondary panel for determinant errors
`det_err = |det(DΦ) − 1|`.

Non-positive and non-finite entries are dropped, and legends are omitted on empty panels.

The dictionary form reads an archive whose `"kind"` is `"symplecticity"`, requiring `"labels"` and
`"defects"` and accepting optional `"det_err"` and `"title"`.
"""
function plot_symplecticity_audit end

"""
    figures(data) -> Figure

The figure one archive earns, dispatched on `data["kind"]`:

  - `"solution"`: [`plot_solution`](@ref)
  - `"energy"`: [`plot_energy_error`](@ref)
  - `"pareto"`: [`plot_pareto_frontier`](@ref)
  - `"conditioning"`: [`plot_conditioning_history`](@ref)
  - `"spectrum"`: [`plot_singular_spectrum`](@ref)
  - `"vlasov"`: [`plot_vlasov_diagnostics`](@ref)
  - `"symplecticity"`: [`plot_symplecticity_audit`](@ref)

`data` is a run's archive as a plain dictionary. Its `"kind"` selects the shape of figure, and a
missing or unrecognised `"kind"` raises an `ArgumentError` rather than guessing.
"""
function figures end

end
