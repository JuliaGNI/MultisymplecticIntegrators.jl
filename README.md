# MultisymplecticIntegrators.jl

implementation of multi-symplectic schemes in julia


## Development

Every integrator family of the old stack at `294f023` is either on the current GeometricBase stack
or retired; the manual has a page with a running example for each kept family, and a map from every
old feature to its test and its page, or to the record of its retirement. `julia = "1.13"` is the
floor, and every dependency has a `[compat]` entry.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for git-hook setup and checks.
