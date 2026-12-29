using MultisymplecticIntegrators
using Documenter

DocMeta.setdocmeta!(MultisymplecticIntegrators, :DocTestSetup,
    :(using MultisymplecticIntegrators); recursive = true)

makedocs(;
    modules = [MultisymplecticIntegrators],
    authors = "Michael Kraus",
    repo = Remotes.GitHub("JuliaGNI", "MultisymplecticIntegrators.jl"),
    sitename = "MultisymplecticIntegrators.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://JuliaGNI.github.io/MultisymplecticIntegrators.jl",
        edit_link = "main",
        assets = String[],
        # its five tables take the page above the limit of 200 KiB, which holds for every other page
        size_threshold_ignore = ["leaf_ansatz.md"]
    ),
    pages = [
        "Home" => "index.md",
        "The families" => [
            "The B-spline family" => "bspline.md",
            "The spatial ELM ansatz" => "spatial_elm.md",
            "The fixed-boundary network" => "fixed_boundary.md",
            "The space-time cells" => "cells.md",
            "The box scheme" => "box_scheme.md",
            "The first-order multisymplectic form" => "multisymplectic_form.md"
        ],
        "The initial guess" => "guess.md",
        "Verification" => "verification.md",
        "From the old stack" => "inventory.md",
        "The slab seam" => "seam.md",
        "Library" => "library.md",
        "The round-off bound" => "roundoff.md",
        "The ansatz families" => "ansatz.md",
        "The warped spline ansatz" => "warped_spline.md",
        "The variational functional tensor train" => "variational_ftt.md",
        "The zoom-composed ansatz" => "zoom_composed.md",
        "The Koopman–van Hove wavefunction" => "rational_chebyshev_kvh.md",
        "The method of lines" => "method_of_lines.md",
        "The moving-atom ansatz" => "moving_atoms.md",
        "Scalar laws and families on a leaf" => "leaf_ansatz.md",
        "Couplings and initial guesses" => "couplings.md",
        "Multisymplectic integrators" => "multisymplectic_integrators.md",
        "Multisymplectic Runge–Kutta integrators" => "multisymplectic_rk.md",
        "Example problems and figures" => "problems.md",
        "Diagnostics" => "diagnostics.md"
    ]
)

deploydocs(;
    repo = "github.com/JuliaGNI/MultisymplecticIntegrators.jl",
    devbranch = "main"
)
